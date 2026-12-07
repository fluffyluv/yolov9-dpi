#!/usr/bin/env python3
"""Remove the SDK's inherited scaler logit from a single-convolution probe."""

import argparse
import json
from pathlib import Path
import struct


def hide_scaler(desc):
    if (desc['output_block'] != [0, 1] or desc['n_block'] != 2
            or desc['blocks'][0]['operation'] != 'Scaler'
            or desc['blocks'][1]['input_from'] != 0):
        raise ValueError('Expected the scaler and its single consumer to be listed as outputs')
    desc['output_block'] = [1]
    desc['output_shape'] = desc['output_shape'][1:]
    desc['blocks'][0]['is_logit'] = False
    return desc


def rewrite(data):
    offset = 0
    parts = []
    descriptors = 0
    while offset < len(data):
        kind, size = struct.unpack_from('<II', data, offset)
        offset += 8
        payload = data[offset:offset + size]
        if len(payload) != size:
            raise ValueError('Truncated TACHY runtime partition')
        offset += size
        if kind == 2:
            payload = json.dumps(hide_scaler(json.loads(payload))).encode()
            descriptors += 1
        parts.extend((struct.pack('<II', kind, len(payload)), payload))
    if descriptors != 1:
        raise ValueError(f'Expected one runtime descriptor, got {descriptors}')
    return b''.join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    result = rewrite(args.source.read_bytes())
    with args.destination.open('xb') as out:
        out.write(result)


if __name__ == '__main__':
    main()
