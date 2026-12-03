# SNGPKG layout (https://github.com/mdsitton/SngFileFormat), little-endian:
#   'SNGPKG', uint32 version, 16-byte XOR mask
#   uint64 metadata byte length, uint64 pair count, N * (int32 len, key, int32 len, value)
#   uint64 file index byte length, uint64 file count,
#     N * (uint8 name len, name, uint64 size, uint64 absolute offset)
#   uint64 file data byte length, then file data where
#     byte i of each file = stored ^ mask[i % 16] ^ (i & 0xFF)

import struct
from pathlib import Path

import numpy as np

SNG_MAGIC = b'SNGPKG'
XOR_MASK_LEN = 16


def _read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _read_string(f, len_fmt):
    return f.read(_read(f, len_fmt)).decode('utf-8', errors='replace')


def _unmask(data, mask):
    i = np.arange(len(data))
    key = np.frombuffer(mask, dtype=np.uint8)[i % XOR_MASK_LEN] ^ (i & 0xFF).astype(np.uint8)
    return (np.frombuffer(data, dtype=np.uint8) ^ key).tobytes()


def extract_sng(sng_path, dest_dir):
    dest_dir = Path(dest_dir)
    with Path(sng_path).open('rb') as f:
        magic = f.read(len(SNG_MAGIC))
        if magic != SNG_MAGIC:
            raise ValueError(f'Not a valid .sng file (bad magic): {magic!r}')
        _read(f, '<I')
        mask = f.read(XOR_MASK_LEN)

        _read(f, '<Q')
        metadata = {}
        for _ in range(_read(f, '<Q')):
            key = _read_string(f, '<i')
            metadata[key] = _read_string(f, '<i')

        _read(f, '<Q')
        files = [
            (_read_string(f, '<B'), _read(f, '<Q'), _read(f, '<Q')) for _ in range(_read(f, '<Q'))
        ]

        dest_dir.mkdir(parents=True, exist_ok=True)
        for name, size, offset in files:
            f.seek(offset)
            (dest_dir / Path(name).name).write_bytes(_unmask(f.read(size), mask))
    return metadata
