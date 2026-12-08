#!/usr/bin/env python3
"""Temporary official host-firmware inference probe. Caller must restore firmware."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np


def fix_spi_last_chunk(writes):
    """Correct the SDK SPI sender's absolute end offset for partial chunks."""
    from tachy_rt.interface.interface_spi import SPI

    def write_data(self, buf, index):
        start = self.buffer_size * index
        end = min(start + self.buffer_size, self.total_size)
        chunk = memoryview(buf)[start:end]
        if len(chunk) != end - start:
            raise ValueError('SPI payload length does not match announced length')
        if end == self.total_size:
            writes.append({'total':self.total_size,'buffer_size':self.buffer_size,
                           'last_start':start,'last_bytes':len(chunk)})
        self.spi.spi_write(self.addr, np.frombuffer(chunk, np.uint8))

    SPI._write_data = write_data


def direct_single_output(rt, interface, model_path, image, reference, output):
    """Exercise the SDK debug path without the inference-instance transport."""
    from tachy_rt.utils.tachyrt_model import tachyrt_model

    model = tachyrt_model().load_model(model_path)
    programs = np.frombuffer(model.instruction.tobytes(), dtype='>u4').reshape(-1, 8)
    refs = np.load(reference)
    if len(refs.files) != 1:
        raise ValueError('Direct diagnostic requires one terminal output')
    expected = refs['head0'].transpose(0, 2, 3, 1)[0]
    h, w, c = expected.shape
    if h % 8:
        raise ValueError('Direct diagnostic requires output height aligned to 8')
    values = image.astype(np.float32)/255 if image.dtype == np.uint8 else image
    data = values.transpose(0, 2, 1).astype('>f2').copy()
    raw = rt.dump_height_split_layer(
        interface, model.instruction.reshape(-1, 32), model.parameter, data, None,
        output_addr=int(programs[-1, 7]), output_size=expected.size * 2)
    if raw is None or raw.nbytes != expected.size * 2:
        raise RuntimeError(f'Direct debug read failed: {rt.get_last_error_code()}')
    actual = np.frombuffer(raw.tobytes(), dtype='>f2').reshape(h, c, w).transpose(0, 2, 1)
    if not np.isfinite(actual).all():
        raise RuntimeError('Direct debug read returned nonfinite values')
    np.save(output/'direct_output.npy', actual)
    diff = actual.astype(np.float32) - expected
    return {'relative_l2':float(np.linalg.norm(diff)/(np.linalg.norm(expected)+1e-9)),
            'max_absolute_error':float(np.max(np.abs(diff)))}


def read_probe_activations(rt, model_path, output, tag):
    """Locate the active instructions using an immutable opcode/shape fingerprint."""
    from tachy_rt.utils.tachyrt_model import tachyrt_model

    model = tachyrt_model().load_model(model_path)
    words = np.frombuffer(model.instruction.tobytes(), dtype='>u4').reshape(-1,8)
    blocks = model._descriptor['blocks']
    if not 1 <= len(blocks) == len(words) <= 6:
        raise ValueError('Memory readback is limited to small synthetic probe graphs')
    # The vendor device_info.h assigns 0x10020000 to instruction RAM. The
    # runtime may rebase the four address fields when building an instance.
    base=0x10020000
    dump=rt.mem_read(base,16384,spi_type='host')
    samples=[]
    for dtype in ('>u4','<u4'):
        view=dump.view(dtype)
        for start in np.flatnonzero(view==words[0,0]):
            end=int(start)+words.size
            if end>view.size:
                continue
            candidate=view[int(start):end].reshape(words.shape)
            if np.array_equal(candidate[:,:4],words[:,:4]):
                samples.append((base+4*int(start),dtype,candidate.copy()))
    report={'instruction_matches':[{'address':hex(addr),'word_encoding':dtype,
                                    'addresses':[['0x%08x'%int(v) for v in row[4:]] for row in inst]}
                                   for addr,dtype,inst in samples]}
    (output/f'memory_{tag}_mapping.json').write_text(json.dumps(report,indent=2))
    if len(samples)!=1:
        return
    words=samples[0][2]
    for i, block in enumerate(blocks):
        h,w,c = block['output_shape']
        address = int(words[i,7])
        size = 2*h*w*c
        if address % 8 or size % 8 or not 0x11000000 <= address < address+size <= 0x2a000000:
            continue
        chunks = [rt.mem_read(address+offset,min(16384,size-offset),spi_type='host')
                  for offset in range(0,size,16384)]
        raw = np.concatenate(chunks).view('>f2').reshape(h,c,w).transpose(0,2,1)
        np.save(output/f'memory_{tag}_block{i}.npy',raw)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--firmware',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--input',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--black-reference',type=Path)
    p.add_argument('--alternate-input',type=Path)
    p.add_argument('--alternate-reference',type=Path)
    p.add_argument('--panel-manifest',type=Path)
    p.add_argument('--tc5-stream-manifest',type=Path,
                   help='Stream all fixed TC5 frames, storing only banner detections and Host timing')
    p.add_argument('--device-latency-hz',type=int,choices=(297,),
                   help='Run only the SDK device timing diagnostic at 297 MHz; no frame or camera')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--client-reorder',action='store_true',
                   help='Receive raw FP16 and use the SDK Python reorder instead of native firmware reorder')
    p.add_argument('--direct-single-output',action='store_true',
                   help='Use the SDK debug command for a synthetic single-output graph')
    p.add_argument('--dump-single-conv',action='store_true',
                   help='Replay a small single Conv using the vendor layer debug command')
    p.add_argument('--fix-spi-last-chunk',action='store_true',
                   help='Use corrected SPI buffer slicing in this probe process')
    p.add_argument('--memory-readback',action='store_true',
                   help='Read instruction-declared activation addresses for a small synthetic graph')
    p.add_argument('--zero-repeats',type=int,choices=range(1,9),default=1)
    p.add_argument('--buffers',type=int,choices=range(1,6),default=1)
    p.add_argument('--input-settle-ms',type=int,choices=(0,50,200),default=0)
    p.add_argument('--alternating-cycles',type=int,choices=range(9),default=0,
                   help='Also alternate zero and supplied input, testing the first result after each change')
    p.add_argument('--hard-exit-after-report',action='store_true',
                   help='Only inside the restoring wrapper: skip runtime destructor RPCs after report is durable')
    a=p.parse_args()
    import tachy_rt.core.functions as rt
    report={'firmware':str(a.firmware),'model':str(a.model),'host_mode':True,
            'model_sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),
            'runtime_version':importlib.metadata.version('tachy-rt'),
            'output_reorder':'python-client' if a.client_reorder else 'native-server',
            'standalone_ub_model_tested':False,'success':False}
    if a.fix_spi_last_chunk:
        report['spi_final_writes']=[]
        fix_spi_last_chunk(report['spi_final_writes'])
    a.output.mkdir(parents=True,exist_ok=False)
    made=saved=False
    name='coco_probe'
    itf='spi:host'
    try:
        subprocess.run(['pinctrl','set','4','op','dl'],check=True);time.sleep(3)
        subprocess.run(['pinctrl','set','4','op','dh'],check=True)
        files={'spl':('spl.bin','0x0'),'uboot':('u-boot.bin','0x20000000'),
               'kernel':('image.ub','0x40000000'),'fpga':('fpga_top.bin','0x30000000')}
        data={key:{'path':str(a.firmware/file),'addr':addr} for key,(file,addr) in files.items()}
        if not rt.boot('host',rt.DEV_TACHY_SHIELD,data):raise RuntimeError('Host firmware boot failed')
        report['boot_success']=True
        ok,info=rt.get_device_status(itf)
        report['status_query_success']=bool(ok)
        # Keep raw device metadata only with private experiment artifacts;
        # do not print or copy identifiers into public documentation.
        (a.output/'device_status.json').write_text(json.dumps(info,indent=2,default=str))
        print('DEVICE_STATUS_OK',ok,flush=True)
        if not ok:raise RuntimeError('Host device status query failed')
        if a.device_latency_hz is not None:
            printed = io.StringIO()
            started = time.monotonic()
            with contextlib.redirect_stdout(printed):
                ok = rt.eval_latency(itf,str(a.model),hz=a.device_latency_hz,show=True,dump=False)
            result = printed.getvalue()
            print(result, end='', flush=True)
            found = re.search(r'Total Inference Latency\s*:\s*([0-9.]+)',result)
            if not ok or not found or float(found[1])<=0:
                raise RuntimeError('Device timing did not return a positive result: '+str(rt.get_last_error_code()))
            report['device_latency']={
                'sdk_eval_latency_ms':float(found[1]), 'configured_mhz':a.device_latency_hz,
                'rpc_wall_seconds':time.monotonic()-started,
                'scope':'SDK device timing of commands and parameters, no frame or camera',
            }
            report['success']=True
            return
        if a.dump_single_conv:
            from replay_dump_layer import read_fixture_binaries,replay_single_conv
            if not a.input or not a.reference or not a.black_reference:
                raise ValueError('Layer replay requires feature input and both references')
            image=np.load(a.input)
            if image.dtype != np.float32:
                raise ValueError('Layer replay requires FP16-exact float32 features')
            inp= np.load(a.reference)['head0'][0].transpose(1,2,0)
            zero=np.load(a.black_reference)['head0'][0].transpose(1,2,0)
            black=np.zeros_like(image)
            frames=[('input0',image,inp),('input1',image,inp),('zero0',black,zero),
                    ('zero1',black,zero),('input2',image,inp)]
            inst,param=read_fixture_binaries(a.model)
            report['layer_replay']=replay_single_conv(rt,inst,param,frames,a.output)
            report['success']=True
            return
        if a.direct_single_output:
            if not a.input or not a.reference:
                raise ValueError('Direct diagnostic requires an input and reference')
            report['direct_comparison']=direct_single_output(
                rt,itf,a.model,np.load(a.input),a.reference,a.output)
            report['success']=True
            return
        saved=rt.save_model(itf,name,rt.MODEL_STORAGE_MEMORY,str(a.model),overwrite=True)
        if not saved:raise RuntimeError('Model upload failed: '+str(rt.get_last_error_code()))
        config={'global':{'name':name,'data_type':rt.DTYPE_FLOAT16,'buf_num':a.buffers,
                           'max_batch':1,'npu_mask':1},
                'input':[{'method':rt.INPUT_FMT_BINARY,'std':1.,'mean':0.}],
                'output':{'reorder':not a.client_reorder}}
        made=rt.make_instance(itf,name,name,'frame_split',config)
        if not made:raise RuntimeError('Make instance failed: '+str(rt.get_last_error_code()))
        ok,engine=rt.connect_instance(itf,name)
        if not ok:raise RuntimeError('Connect instance failed')
        report['buffers']=a.buffers
        report['input_settle_ms']=a.input_settle_ms
        if a.input_settle_ms:
            original_set_input=engine._set_input
            def set_input_then_wait(data):
                result=original_set_input(data)
                time.sleep(a.input_settle_ms/1000)
                return result
            engine._set_input=set_input_then_wait
        report['output_shapes']=engine.output_shape
        if a.tc5_stream_manifest:
            from run_tc5_stream import run_tc5_stream
            report['tc5_stream']=run_tc5_stream(engine,a.tc5_stream_manifest,a.output)
            report['success']=True
            return
        if a.panel_manifest:
            from run_reference_panel import run_panel
            report['reference_panel']=run_panel(engine,a.panel_manifest,a.output)
            report['success']=True
            return
        image=np.load(a.input) if a.input else np.zeros((256,416,3),np.uint8)
        if image.ndim != 3 or image.dtype not in (np.dtype('uint8'),np.dtype('float32')) or not np.isfinite(image).all():
            raise ValueError('Expected finite HWC pixels (uint8) or preprocessed features (float32)')
        values = image.astype(np.float32)/255. if image.dtype == np.uint8 else image
        report['input_values']='pixels_normalized_by_255' if image.dtype == np.uint8 else 'preprocessed_float32'
        times=[];outputs=[]
        for index in range(3):
            started=time.monotonic()
            engine.process([[values[None]]])
            result=engine.get_result()
            raw=result['buf'].copy()
            if not raw.size or not np.isfinite(raw).all():raise RuntimeError('Empty/nonfinite NPU output')
            outputs.append(raw);times.append((time.monotonic()-started)*1000)
            print('INFERENCE',index,'elements',raw.size,'ms',times[-1],flush=True)
        np.save(a.output/'npu_output.npy',outputs[-1])
        np.savez(a.output/'repeated_outputs.npz',**{f'iteration{i}':v for i,v in enumerate(outputs)})
        report.update(success=True,output_elements=int(raw.size),
                      wall_ms=times,wall_includes_spi_and_host=True,
                      repeated_max_difference=float(np.max(np.abs(outputs[0]-outputs[-1]))),
                      consecutive_max_differences=[float(np.max(np.abs(b-a))) for a,b in zip(outputs,outputs[1:])])
        if a.reference:
            refs=np.load(a.reference)
            expected=np.concatenate([refs[f'head{i}'].transpose(0,2,3,1).reshape(-1)
                                     for i in range(len(refs.files))])
            if expected.shape!=raw.shape:raise RuntimeError('GPU/NPU output size mismatch')
            diff=raw-expected
            report['comparison']={'max_absolute_error':float(np.max(np.abs(diff))),
                 'mean_absolute_error':float(np.mean(np.abs(diff))),
                 'relative_l2':float(np.linalg.norm(diff)/(np.linalg.norm(expected)+1e-9)),
                 'cosine':float(np.dot(raw,expected)/(np.linalg.norm(raw)*np.linalg.norm(expected)+1e-9))}
        if a.memory_readback:
            report['memory_readback']='validate matched instruction addresses against terminal API tensor before interpreting'
            read_probe_activations(rt,a.model,a.output,'input')
        if a.black_reference:
            refs=np.load(a.black_reference)
            expected=np.concatenate([refs[f'head{i}'].transpose(0,2,3,1).reshape(-1)
                                     for i in range(len(refs.files))])
            errors=[]
            for index in range(a.zero_repeats):
                engine.process([[np.zeros_like(values[None])]])
                black=engine.get_result()['buf'].copy()
                if not np.isfinite(black).all():raise RuntimeError('Nonfinite black-input output')
                if black.shape!=expected.shape:raise RuntimeError('Zero-input GPU/NPU output size mismatch')
                errors.append(float(np.linalg.norm(black-expected)/(np.linalg.norm(expected)+1e-9)))
                if a.zero_repeats>1:
                    np.save(a.output/f'npu_zero_iteration{index}.npy',black)
            np.save(a.output/'npu_black_output.npy',black)
            report['black_comparison']={'relative_l2':float(np.linalg.norm(black-expected)/(np.linalg.norm(expected)+1e-9)),
                 'input_change_max_output_difference':float(np.max(np.abs(black-raw)))}
            if a.zero_repeats>1:
                report['zero_repeated_relative_l2']=errors
            if a.memory_readback:
                read_probe_activations(rt,a.model,a.output,'zero')
        if a.alternating_cycles:
            # An official black-box model may not have public software logits.
            # In that case alternating results are checked for history dependence
            # against separate repeated-input observations, never for accuracy.
            if a.reference and a.black_reference:
                refs=np.load(a.reference)
                sample_target=np.concatenate([refs[f'head{i}'].transpose(0,2,3,1).reshape(-1)
                                              for i in range(len(refs.files))])
                zero_target=expected
                comparison_kind='software_reference'
            elif not a.reference and not a.black_reference:
                sample_target=outputs[-1]
                zero_sample=np.zeros_like(values[None])
                for _ in range(3):
                    engine.process([[zero_sample]])
                    zero_target=engine.get_result()['buf'].copy()
                comparison_kind='repeated_input_anchor'
            else:
                raise ValueError('Alternating probe requires both reference files or neither')
            sequence=[('sample',values[None],sample_target),('zero',np.zeros_like(values[None]),zero_target)]
            if a.alternate_input or a.alternate_reference:
                if not a.alternate_input or not a.alternate_reference:
                    raise ValueError('Provide both the alternate input and its reference')
                alternate=np.load(a.alternate_input)
                if (alternate.shape!=image.shape or alternate.dtype!=image.dtype
                        or not np.isfinite(alternate).all()):
                    raise ValueError('Alternate input must match the primary input layout and dtype')
                alt_values=alternate.astype(np.float32)/255 if alternate.dtype==np.uint8 else alternate
                refs=np.load(a.alternate_reference)
                alt_target=np.concatenate([refs[f'head{i}'].transpose(0,2,3,1).reshape(-1)
                                           for i in range(len(refs.files))])
                sequence=[('sample',values[None],sample_target),('alternate',alt_values[None],alt_target),
                          ('zero',np.zeros_like(values[None]),zero_target)]
            transitions=[]
            for cycle in range(a.alternating_cycles):
                for label,value,target in sequence:
                    engine.process([[value]])
                    data=engine.get_result()['buf'].copy()
                    if data.shape!=target.shape or not np.isfinite(data).all():
                        raise RuntimeError('Invalid alternating result')
                    diff=data-target
                    transitions.append({'cycle':cycle,'input':label,
                        'max_absolute_error':float(np.max(np.abs(diff))),
                        'different_elements':int(np.count_nonzero(diff))})
                    np.save(a.output/f'transition_{cycle}_{label}.npy',data)
            report['alternating']={'comparison_kind':comparison_kind,'frames':transitions}
    except BaseException as error:
        report.update(success=False,error=str(error))
        raise
    finally:
        (a.output/'report.json').write_text(json.dumps(report,indent=2,default=str))
        print('REPORT',json.dumps(report,default=str),flush=True)
        if a.hard_exit_after_report:
            # Native runtime object destructors can wait for another SPI RPC.
            # The caller owns the unconditional full-board restore on exit.
            import sys
            sys.stdout.flush();sys.stderr.flush()
            os._exit(0 if report['success'] else 1)
        # The caller resets the whole board back to its original firmware.
        # A second global-SPI teardown command can wait indefinitely after the
        # frame-split binary-input path; do not block the guaranteed restore.


if __name__=='__main__':main()
