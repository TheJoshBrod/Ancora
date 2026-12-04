import torch

from ancora.data.audio.constants import SR
from ancora.data.audio.encoders import encodec

HOP = 320


def _frames(wav):
    return torch.nn.functional.avg_pool1d(wav, HOP, ceil_mode=True)


def test_chunked_encoding_matches_one_pass(monkeypatch):
    monkeypatch.setattr(encodec, 'CHUNK_S', 1)
    monkeypatch.setattr(encodec, 'CONTEXT_S', 1)
    waveform = torch.randn(1, int(SR * 3.5) + 100)
    chunked = encodec._encode_chunked(_frames, waveform, HOP, 'cpu')
    whole = _frames(waveform.unsqueeze(0)).squeeze(0)
    assert chunked.shape == whole.shape == (1, -(-waveform.shape[-1] // HOP))
    assert torch.allclose(chunked, whole)
