from functools import cache

import numpy as np
import torch
from encodec.model import EncodecModel

DECODE_CHUNK_FRAMES = 1500


@cache
def _load_model(device: str) -> EncodecModel:
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(6.0)
    return model.to(device).eval()


class EncodecCodes:
    name = 'encodec'
    filename = 'audio_codes'
    beat_synced = False

    def __init__(self, device: str):
        self.device = device
        self.model = _load_model(device)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor, subdiv_times_s: np.ndarray) -> np.ndarray:
        frames = self.model.encode(waveform.unsqueeze(0).to(self.device))
        codes = torch.cat([f[0] for f in frames], dim=-1)
        return codes.squeeze(0).cpu().numpy().astype(np.int16)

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
        z = self.model.encoder(waveform.unsqueeze(0).to(self.device))
        return z.squeeze(0).cpu().numpy().astype(np.float16)
