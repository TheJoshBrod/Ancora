import torch
import torchaudio

from ancora.data.audio.constants import SR
from ancora.data.audio.encoders import mel


def test_chunked_logmel_matches_one_centred_pass(monkeypatch):
    monkeypatch.setattr(mel, 'CHUNK_FRAMES', 50)
    waveform = torch.randn(1, SR + 777)
    encoder = mel.BeatSyncMel('cpu')
    whole = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=mel.N_FFT, hop_length=encoder.hop, n_mels=encoder.n_mels
    )(waveform).squeeze(0)
    expected = torch.log(whole + 1e-5).T
    assert torch.allclose(encoder._logmel(waveform), expected, atol=1e-4)
