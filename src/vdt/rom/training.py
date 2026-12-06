"""LSTM latent dynamics shared by POD-LSTM and CAE-LSTM, and its training.

The model is a discrete map on the scaled state x = [latent, y] conditioned on
the reduced velocity:

    (h_{k+1}, c_{k+1}) = LSTM([x_k, u(Ur)], (h_k, c_k)),
    x_{k+1} = x_k + W h_{k+1} + b,

where u(Ur) is the standardised Ur. The full ROM state is (x, h, c).

Training has two phases (exposure bias):

1. Teacher forcing: the input at every step is the true x_k.
2. Rollout training: after a teacher-forced warm-up the model is fed its own
   predictions for K steps; K grows linearly from 1 to ``rollout_max`` over the
   phase (a curriculum). The loss is taken on the free-running steps.

Validation uses closed-loop rollouts on the held-out end of each training run
(split by time); the checkpoint with the lowest validation rollout error is kept.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)


class LSTMDynamics(nn.Module):
    """Residual LSTM map on the scaled ROM state, conditioned on Ur."""

    def __init__(self, n_x: int, hidden: int, layers: int, ur_mean: float, ur_std: float) -> None:
        super().__init__()
        self.n_x, self.hidden, self.layers = n_x, hidden, layers
        self.lstm = nn.LSTM(n_x + 1, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, n_x)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("ur_mean", torch.tensor(float(ur_mean)))
        self.register_buffer("ur_std", torch.tensor(float(ur_std)))

    def _inp(self, x: torch.Tensor, ur: torch.Tensor) -> torch.Tensor:
        u = (ur - self.ur_mean) / self.ur_std
        return torch.cat([x, u[..., None].expand(*x.shape[:-1], 1)], dim=-1)

    def teacher(
        self, xs: torch.Tensor, ur: torch.Tensor, hc: tuple | None = None
    ) -> tuple[torch.Tensor, tuple]:
        """One-step predictions along a true sequence.

        Args:
            xs: (B, T, n_x) true states; ur: (B,) or (B, T) reduced velocity.

        Returns:
            (B, T, n_x) predictions of x_{k+1} from x_k, and the final (h, c).
        """
        u = ur if ur.dim() == 2 else ur[:, None].expand(-1, xs.shape[1])
        out, hc = self.lstm(self._inp(xs, u), hc)
        return xs + self.head(out), hc

    def step(
        self, x: torch.Tensor, ur: torch.Tensor, hc: tuple | None
    ) -> tuple[torch.Tensor, tuple]:
        """One closed-loop step. x: (B, n_x), ur: (B,). Returns x_next (B, n_x), (h, c)."""
        out, hc = self.lstm(self._inp(x, ur)[:, None, :], hc)
        return x + self.head(out[:, 0]), hc

    def rollout(
        self, x_warm: torch.Tensor, ur: torch.Tensor, n: int, ur_future: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Teacher-forced warm-up on x_warm (B, W, n_x), then n closed-loop steps.

        Returns (B, n, n_x): the states after the warm-up window. The first
        returned state is the prediction of the step after the last warm-up state.
        """
        _pred, hc = self.teacher(x_warm[:, :-1], ur, None) if x_warm.shape[1] > 1 else (None, None)
        x = x_warm[:, -1]
        outs = []
        for k in range(n):
            u = ur if ur_future is None else ur_future[:, k]
            x, hc = self.step(x, u, hc)
            outs.append(x)
        return torch.stack(outs, dim=1)


@dataclass
class TrainSet:
    """Scaled training sequences: one (T, n_x) array and one Ur value per run."""

    xs: list[np.ndarray]
    urs: list[float]


@dataclass
class TrainLog:
    tf_loss: list[float] = field(default_factory=list)
    ro_loss: list[float] = field(default_factory=list)
    val: list[tuple[int, float]] = field(default_factory=list)
    best_epoch: int = -1
    best_val: float = float("inf")


def _windows(
    ts: TrainSet, length: int, batch: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of ``length`` steps (B, length, n_x) and their Ur (B,)."""
    usable = [i for i, x in enumerate(ts.xs) if len(x) > length]
    runs = rng.choice(usable, size=batch)
    xs, us = [], []
    for i in runs:
        a = rng.integers(0, len(ts.xs[i]) - length + 1)
        xs.append(ts.xs[i][a : a + length])
        us.append(ts.urs[i])
    return (
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(us, dtype=torch.float32),
    )


def validation_error(model: LSTMDynamics, val: TrainSet, warm: int, max_steps: int) -> float:
    """Mean squared closed-loop rollout error (scaled units) over the validation runs.

    Each validation sequence starts with ``warm`` teacher-forced steps (the end
    of the training portion) followed by up to ``max_steps`` free steps.
    """
    model.eval()
    errs = []
    with torch.no_grad():
        for x, u in zip(val.xs, val.urs, strict=True):
            n = min(max_steps, len(x) - warm)
            if n < 1:
                continue
            xt = torch.tensor(x[None], dtype=torch.float32)
            pred = model.rollout(xt[:, :warm], torch.tensor([u], dtype=torch.float32), n)
            errs.append(float(((pred - xt[:, warm : warm + n]) ** 2).mean()))
    model.train()
    return float(np.mean(errs)) if errs else float("nan")


def train_lstm(
    model: LSTMDynamics,
    train: TrainSet,
    val: TrainSet,
    *,
    lr: float,
    batch: int,
    tf_epochs: int,
    ss_epochs: int,
    seq_len: int,
    rollout_max: int,
    warm: int,
    weight_decay: float,
    grad_clip: float,
    batches_per_epoch: int,
    input_noise: float,
    val_every: int,
    val_steps: int,
    seed: int,
) -> TrainLog:
    """Teacher forcing, then rollout training with a growing horizon. Keeps the best checkpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = tf_epochs + ss_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total), eta_min=lr * 0.05)
    tl = TrainLog()
    best = copy.deepcopy(model.state_dict())
    for ep in range(total):
        losses = []
        for _ in range(batches_per_epoch):
            if ep < tf_epochs:
                xb, ub = _windows(train, seq_len + 1, batch, rng)
                inp = xb[:, :-1] + input_noise * torch.randn_like(xb[:, :-1])
                pred, _ = model.teacher(inp, ub)
                loss = ((pred - xb[:, 1:]) ** 2).mean()
            else:
                frac = (ep - tf_epochs + 1) / max(1, ss_epochs)
                k = max(1, round(frac * rollout_max))
                xb, ub = _windows(train, warm + k, batch, rng)
                warm_in = xb[:, :warm] + input_noise * torch.randn_like(xb[:, :warm])
                pred = model.rollout(warm_in, ub, k)
                loss = ((pred - xb[:, warm : warm + k]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            losses.append(loss.item())
        sched.step()
        (tl.tf_loss if ep < tf_epochs else tl.ro_loss).append(float(np.mean(losses)))
        if (ep + 1) % val_every == 0 or ep == total - 1:
            v = validation_error(model, val, warm, val_steps)
            tl.val.append((ep, v))
            # checkpoints are selected only in the rollout phase (or at the end if there is none)
            if (ep >= tf_epochs or ss_epochs == 0) and v < tl.best_val:
                tl.best_val, tl.best_epoch = v, ep
                best = copy.deepcopy(model.state_dict())
    if tl.best_epoch < 0:
        tl.best_epoch = total - 1
        best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval()
    return tl
