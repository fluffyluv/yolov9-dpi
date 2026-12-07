#!/usr/bin/env python3
"""Temporary official host-firmware inference probe. Caller must restore firmware."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--firmware',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--input',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import tachy_rt.core.functions as rt
    report={'firmware':str(a.firmware),'model':str(a.model),'host_mode':True,
            'standalone_ub_model_tested':False,'success':False}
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
        print('DEVICE_STATUS_OK',ok,flush=True)
        if not ok:raise RuntimeError('Host device status query failed')
        saved=rt.save_model(itf,name,rt.MODEL_STORAGE_MEMORY,str(a.model),overwrite=True)
        if not saved:raise RuntimeError('Model upload failed: '+str(rt.get_last_error_code()))
        config={'global':{'name':name,'data_type':rt.DTYPE_FLOAT16,'buf_num':1,
                           'max_batch':1,'npu_mask':1},
                'input':[{'method':rt.INPUT_FMT_BINARY,'std':255.,'mean':0.}],
                'output':{'reorder':True}}
        made=rt.make_instance(itf,name,name,'frame_split',config)
        if not made:raise RuntimeError('Make instance failed: '+str(rt.get_last_error_code()))
        ok,engine=rt.connect_instance(itf,name)
        if not ok:raise RuntimeError('Connect instance failed')
        report['output_shapes']=engine.output_shape
        image=np.load(a.input) if a.input else np.zeros((256,416,3),np.uint8)
        times=[];outputs=[]
        for index in range(3):
            started=time.monotonic()
            engine.process([[image[None].astype(np.float32)]])
            result=engine.get_result()
            raw=result['buf'].copy()
            if not raw.size or not np.isfinite(raw).all():raise RuntimeError('Empty/nonfinite NPU output')
            outputs.append(raw);times.append((time.monotonic()-started)*1000)
            print('INFERENCE',index,'elements',raw.size,'ms',times[-1],flush=True)
        np.save(a.output/'npu_output.npy',outputs[-1])
        report.update(success=True,output_elements=int(raw.size),
                      wall_ms=times,wall_includes_spi_and_host=True,
                      repeated_max_difference=float(np.max(np.abs(outputs[0]-outputs[-1]))))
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
    except BaseException as error:
        report.update(success=False,error=str(error))
        raise
    finally:
        (a.output/'report.json').write_text(json.dumps(report,indent=2,default=str))
        print('REPORT',json.dumps(report,default=str),flush=True)
        if made:rt.deinit_instance(itf,name)
        if saved:rt.delete_model(itf,name)


if __name__=='__main__':main()
