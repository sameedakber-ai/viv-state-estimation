"""Convolutional autoencoder (CAE) for the masked field; its latent vector feeds the LSTM.

Encoder: four stride-2 3x3 convolutions (GELU) and a linear layer to the latent
vector of dimension d. Decoder: the mirror image with transposed convolutions;
the output is cropped to the grid. Input and output are the field minus its
training mean, divided by its training standard deviation; masked points are
zero and excluded from the loss. The latent dimension is chosen on the
validation split (end of each training run, by time).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)


def _conv_out(n: int) -> int:
    return (n - 1) // 2 + 1  # 3x3, stride 2, padding 1


class ConvAE(nn.Module):
    """CAE for a (1, ny, nx) field."""

    def __init__(self, ny: int, nx: int, channels: list[int], latent: int) -> None:
        super().__init__()
        self.ny, self.nx = ny, nx
        enc, shapes = [], [(ny, nx)]
        c_in = 1
        for c in channels:
            enc += [nn.Conv2d(c_in, c, 3, stride=2, padding=1), nn.GELU()]
            c_in = c
            shapes.append((_conv_out(shapes[-1][0]), _conv_out(shapes[-1][1])))
        self.enc = nn.Sequential(*enc)
        self.h, self.w = shapes[-1]
        self.c_last = channels[-1]
        flat = self.c_last * self.h * self.w
        self.to_z = nn.Linear(flat, latent)
        self.from_z = nn.Linear(latent, flat)
        dec = []
        chans = [*channels[::-1], 1]
        for i in range(len(channels)):
            target = shapes[-(i + 2)]
            got = (shapes[-(i + 1)][0] - 1) * 2 + 1, (shapes[-(i + 1)][1] - 1) * 2 + 1
            pad = (target[0] - got[0], target[1] - got[1])
            dec.append(
                nn.ConvTranspose2d(
                    chans[i], chans[i + 1], 3, stride=2, padding=1, output_padding=pad
                )
            )
            if i < len(channels) - 1:
                dec.append(nn.GELU())
        self.dec = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1, ny, nx) -> (B, d)."""
        return self.to_z(self.enc(x).flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(B, d) -> (B, 1, ny, nx)."""
        h = self.from_z(z).view(-1, self.c_last, self.h, self.w)
        return self.dec(h)[..., : self.ny, : self.nx]


@dataclass
class CAEEncoder:
    """Numpy interface to a trained :class:`ConvAE` (same interface as POD)."""

    model: ConvAE
    mask: np.ndarray
    mean: np.ndarray  # (ny, nx) training mean field
    std: float  # training standard deviation of the centred field (fluid points)

    @property
    def r(self) -> int:
        return self.model.to_z.out_features

    def _norm(self, field: np.ndarray) -> torch.Tensor:
        f = (field - self.mean) / self.std
        f[:, self.mask] = 0.0
        return torch.tensor(f[:, None], dtype=torch.float32)

    def encode(self, field: np.ndarray, batch: int = 256) -> np.ndarray:
        out = []
        with torch.no_grad():
            for a in range(0, len(field), batch):
                out.append(self.model.encode(self._norm(field[a : a + batch])).numpy())
        return np.concatenate(out).astype(np.float64)

    def decode(self, z: np.ndarray, batch: int = 256) -> np.ndarray:
        out = []
        with torch.no_grad():
            for a in range(0, len(z), batch):
                zt = torch.tensor(z[a : a + batch], dtype=torch.float32)
                out.append(self.model.decode(zt)[:, 0].numpy())
        f = np.concatenate(out) * self.std + self.mean
        f[:, self.mask] = 0.0
        return f.astype(np.float32)


def masked_relative_error(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    """Mean over snapshots of ||pred - true|| / ||true|| on fluid points."""
    keep = ~mask
    num = np.linalg.norm((pred - true)[:, keep], axis=1)
    den = np.linalg.norm(true[:, keep], axis=1)
    return float(np.mean(num / den))


def train_cae(
    train_field: np.ndarray,
    val_field: np.ndarray,
    mask: np.ndarray,
    channels: list[int],
    latent: int,
    epochs: int,
    lr: float,
    batch: int,
    seed: int,
) -> tuple[CAEEncoder, dict]:
    """Train a CAE, keeping the epoch with the lowest validation loss.

    Returns the encoder and a log.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = train_field.mean(axis=0)
    keep = ~mask
    std = float((train_field - mean)[:, keep].std())
    ny, nx = mask.shape
    model = ConvAE(ny, nx, channels, latent)
    enc = CAEEncoder(model=model, mask=mask, mean=mean, std=std)
    xt = enc._norm(train_field)
    xv = enc._norm(val_field)
    w = torch.tensor(keep[None, None], dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    best, best_val, hist = copy.deepcopy(model.state_dict()), float("inf"), []
    n = len(xt)
    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for a in range(0, n, batch):
            xb = xt[perm[a : a + batch]]
            rec = model.decode(model.encode(xb))
            loss = (((rec - xb) ** 2) * w).sum() / (w.sum() * len(xb))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = 0.0
            for a in range(0, len(xv), 256):
                xb = xv[a : a + 256]
                vl += float(((((model.decode(model.encode(xb)) - xb) ** 2) * w).sum()) / w.sum())
            vl /= len(xv)
        hist.append((tot / n, vl))
        if vl < best_val:
            best_val, best = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval()
    val_rel = masked_relative_error(enc.decode(enc.encode(val_field)), val_field, mask)
    return enc, {"history": hist, "best_val_mse": best_val, "val_rel_err": val_rel}


def choose_latent(errors: dict[int, float], rel_slack: float) -> int:
    """Smallest latent dimension whose validation error is within ``rel_slack`` of the best."""
    best = min(errors.values())
    return min(d for d, e in errors.items() if e <= best * (1.0 + rel_slack))
