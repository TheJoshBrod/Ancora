import numpy as np
import torch
import torchaudio

from ancora.data.audio.constants import SR

# 5 ms frames resolve 48 subdivisions per beat up to 250 BPM
HOP_S = 0.005
N_FFT = 2048
CHUNK_FRAMES = 12000


class BeatSyncMel:
    name = 'mel'
    filename = 'mel_beat48'
    beat_synced = True

    def __init__(self, device: str, n_mels: int = 80):
        self.device = device
        self.n_mels = n_mels
        self.hop = round(SR * HOP_S)
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SR, n_fft=N_FFT, hop_length=self.hop, n_mels=n_mels, center=False
        ).to(device)

    # Same frames as a centred STFT over the whole song, but GPU memory stays bounded
    def _logmel(self, waveform):
        padded = torch.nn.functional.pad(waveform, (N_FFT // 2, N_FFT // 2), mode='reflect')
        n_frames = 1 + waveform.shape[-1] // self.hop
        parts = []
        for start in range(0, n_frames, CHUNK_FRAMES):
            end = min(start + CHUNK_FRAMES, n_frames)
            chunk = padded[..., start * self.hop : (end - 1) * self.hop + N_FFT]
            parts.append(self.mel(chunk.to(self.device)).squeeze(0))
        return torch.log(torch.cat(parts, dim=-1) + 1e-5).T

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, subdiv_times_s: np.ndarray) -> np.ndarray:
        logmel = self._logmel(waveform)
        pos = torch.as_tensor(
            np.asarray(subdiv_times_s) * SR / self.hop,
            dtype=torch.float32,
            device=self.device,
        )
        pos = pos.clamp(0, logmel.shape[0] - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp(max=logmel.shape[0] - 1)
        w = (pos - lo.float()).unsqueeze(1)
        out = logmel[lo] * (1 - w) + logmel[hi] * w
        return out.cpu().numpy().astype(np.float16)
