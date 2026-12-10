from functools import cache

import numpy as np
import torch
from encodec.model import EncodecModel

from ancora.data.audio.constants import SR

CHUNK_S = 60
CONTEXT_S = 20
DECODE_CHUNK_FRAMES = 1500


@cache
def _load_model(device: str) -> EncodecModel:
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(6.0)
    return model.to(device).eval()


# One pass needs ~1 GB of GPU memory per minute of audio, so encode in chunks. The encoder
# is causal but has an LSTM; 20 s of left context keeps codes within ~3% of a single pass.
def _encode_chunked(fn, waveform, hop, device):
    chunk, context = CHUNK_S * SR // hop * hop, CONTEXT_S * SR // hop * hop
    wav = waveform.unsqueeze(0)
    parts = []
    for start in range(0, wav.shape[-1], chunk):
        lo = max(0, start - context)
        out = fn(wav[..., lo : start + chunk].to(device))
        parts.append(out[..., (start - lo) // hop :].cpu())
    return torch.cat(parts, dim=-1).squeeze(0)


class EncodecCodes:
    name = 'encodec'
    filename = 'audio_codes'
    beat_synced = False

    def __init__(self, device: str):
        self.device = device
        self.model = _load_model(device)

    def _codes(self, wav):
        return torch.cat([f[0] for f in self.model.encode(wav)], dim=-1)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, subdiv_times_s: np.ndarray) -> np.ndarray:
        codes = _encode_chunked(self._codes, waveform, self.model.encoder.hop_length, self.device)
        return codes.numpy().astype(np.int16)

    @torch.no_grad()
    def decode(self, codes: np.ndarray) -> torch.Tensor:
        codes_t = torch.as_tensor(codes.astype(np.int64), device=self.device)[None]
        parts = [
            self.model.decode([(codes_t[..., s : s + DECODE_CHUNK_FRAMES], None)])[0].cpu()
            for s in range(0, codes_t.shape[-1], DECODE_CHUNK_FRAMES)
        ]
        wav = torch.cat(parts, dim=-1)
        return wav / (wav.abs().max() + 1e-8)


class EncodecLatents:
    name = 'latents'
    filename = 'encodec_latents'
    beat_synced = False

    def __init__(self, device: str):
        self.device = device
        self.model = _load_model(device)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, subdiv_times_s: np.ndarray) -> np.ndarray:
        z = _encode_chunked(
            self.model.encoder, waveform, self.model.encoder.hop_length, self.device
        )
        return z.numpy().astype(np.float16)
