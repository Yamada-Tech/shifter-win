"""Portable MTP proposal format and shortlist metadata."""

import base64
import binascii
import re

import numpy as np


def parse_format(value):
    from shifter_quant import Format

    if not isinstance(value, str):
        raise ValueError('MTP proposal format must be a string')
    sq = re.fullmatch(r'SQ([2-6])-G(\d+)-?A(\d+)S(\d+)', value, re.I | re.ASCII)
    if sq:
        bits, group, append, shift = map(int, sq.groups())
        return f'SQ{bits}-G{group}A{append}S{shift}', Format.sq(bits, group, append, shift), False
    flat = re.fullmatch(r'INT([2-68])(?:-H(\d+))?', value, re.I | re.ASCII)
    if flat:
        bits = int(flat[1])
        height = int(flat[2] or 512)
        if not 2 <= height <= 4096 or height & (height-1):
            raise ValueError('MTP Hadamard size must be a power of two from 2 to 4096')
        codec = 'int8-channel-v1' if bits == 8 else Format(bits, 1, 0)
        return f'INT{bits}-H{height}', codec, height
    raise ValueError('Expected SQx-GyAmSn, INTx-Hy, auto or full for MTP drafting')


def shortlist(config):
    if not isinstance(config, dict) or set(config) - {'format', 'token_ids'} or 'format' not in config:
        raise ValueError('Invalid GGUF MTP proposal configuration')
    if 'token_ids' not in config:
        return None
    raw = config['token_ids']
    if not isinstance(raw, str) or not raw or len(raw) > 2_000_000:
        raise ValueError('Invalid GGUF MTP shortlist')
    try:
        data = base64.b64decode(raw, validate=True)
    except binascii.Error as error:
        raise ValueError('Invalid GGUF MTP shortlist') from error
    if len(data) % 4:
        raise ValueError('MTP shortlist must contain little-endian int32 token IDs')
    return np.frombuffer(data, dtype='<i4')
