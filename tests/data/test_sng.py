import struct

import pytest

from ancora.data.sng import extract_sng

MASK = bytes(range(100, 116))
FILES = {'notes.chart': b'[Song]\n{\n}\n' * 30, 'song.opus': bytes(range(256)) * 3}
METADATA = {'name': 'Test Song', 'artist': 'Tester'}


def _string(text, len_fmt):
    raw = text.encode()
    return struct.pack(len_fmt, len(raw)) + raw


def write_sng(path, files=FILES, metadata=METADATA):
    meta = b''.join(_string(k, '<i') + _string(v, '<i') for k, v in metadata.items())
    header = b'SNGPKG' + struct.pack('<I', 1) + MASK
    header += struct.pack('<QQ', len(meta) + 8, len(metadata)) + meta
    index_len = sum(1 + len(n.encode()) + 16 for n in files) + 8
    offset = len(header) + 8 + index_len + 8
    index, data = b'', b''
    for name, content in files.items():
        index += _string(name, '<B') + struct.pack('<QQ', len(content), offset + len(data))
        data += bytes(b ^ MASK[i % 16] ^ (i & 0xFF) for i, b in enumerate(content))
    body = struct.pack('<QQ', index_len, len(files)) + index + struct.pack('<Q', len(data)) + data
    path.write_bytes(header + body)


def test_extracts_files_and_metadata(tmp_path):
    write_sng(tmp_path / 'song.sng')
    metadata = extract_sng(tmp_path / 'song.sng', tmp_path / 'out')
    assert metadata == METADATA
    assert {p.name: p.read_bytes() for p in (tmp_path / 'out').iterdir()} == FILES


def test_rejects_other_files(tmp_path):
    (tmp_path / 'song.sng').write_bytes(b'PK\x03\x04' + bytes(40))
    with pytest.raises(ValueError, match='bad magic'):
        extract_sng(tmp_path / 'song.sng', tmp_path / 'out')
    assert not (tmp_path / 'out').exists()
