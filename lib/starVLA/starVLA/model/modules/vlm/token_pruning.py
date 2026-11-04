"""Visual-token pruning between the vision encoder and the language model (sequence shortened before the LLM).

Selection per sample from the image-token embeddings the LLM would read (vision encoder + merger output), per frame:

- ``hst``: History-Conditioned Spatio-Temporal pruning (Wang et al., arXiv 2603.06480, training-free).
  Base importance I_base(i) = min-max normalised cos(f_i, g) with g the frame's global feature (the paper's [CLS];
  Qwen3.5's vision encoder has none, so the mean patch feature, as the paper suggests for CLS-free encoders).
  Current frame: A-MMR on I_base. History frames: relevance R(i) = max_k cos(f_i, c_k) over the tokens kept from the
  current frame, I_final = I_base (alpha + (1 - alpha) R), then A-MMR on I_final.
  A-MMR (greedy): pick argmax_i I(i) (1 - max_{j selected} cos(f_i, f_j)).
- ``divprune``: max-min diversity only (DivPrune; A-MMR with I = 1), started from the token least similar to g.
- ``random``: uniform random subset.

``keep_ratio`` is the share of the current frame's tokens kept, ``history_keep_ratio`` the share of every history
frame's (0 removes the history frames' image tokens; their vision start / end tokens stay).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

METHODS = ("none", "hst", "divprune", "random")


def num_kept(n: int, ratio: float) -> int:
    return 0 if ratio <= 0 else min(n, max(1, int(math.ceil(n * ratio))))


def base_importance(f: torch.Tensor) -> torch.Tensor:
    """(N, D) unit-norm features -> (N,) min-max normalised cosine to the frame's mean feature."""
    a = f @ F.normalize(f.mean(0), dim=0)
    return (a - a.min()) / (a.max() - a.min() + 1e-6)


def a_mmr(f: torch.Tensor, importance: torch.Tensor, k: int, first: Optional[int] = None) -> torch.Tensor:
    """Greedy importance x distinctness selection of k of the N unit-norm features f (N, D) -> indices (k,)."""
    n = f.shape[0]
    if k >= n:
        return torch.arange(n, device=f.device)
    chosen = torch.zeros(n, dtype=torch.bool, device=f.device)
    max_sim = torch.zeros(n, dtype=f.dtype, device=f.device)
    out = []
    for step in range(k):
        if step == 0 and first is not None:
            i = torch.as_tensor(first, device=f.device)
        else:
            score = (importance * (1 - max_sim)).masked_fill(chosen, float("-inf"))
            i = score.argmax()
        out.append(i)
        chosen[i] = True
        max_sim = torch.maximum(max_sim, f @ f[i])
    return torch.stack(out)


@torch.no_grad()
def select_visual(feats: torch.Tensor, frame_ids: torch.Tensor, method: str, keep_ratio: float,
                  history_keep_ratio: float, alpha: float = 0.5, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """One sample. feats (N, D): its image-token embeddings in sequence order, frame_ids (N,) frame index of each (the
    last frame is the current one). Returns (N,) bool: tokens kept."""
    keep = torch.zeros(feats.shape[0], dtype=torch.bool, device=feats.device)
    f_all = F.normalize(feats.float(), dim=-1)
    frames = frame_ids.unique(sorted=True)
    current = frames[-1]
    kept_current = None
    for v in [current] + [v for v in frames.tolist() if v != int(current)]:  # current frame first (HST queries)
        idx = (frame_ids == v).nonzero().squeeze(1)
        k = num_kept(len(idx), keep_ratio if v == int(current) else history_keep_ratio)
        if k == 0:
            continue
        f = f_all[idx]
        if method == "random":
            sel = torch.randperm(len(idx), generator=generator)[:k].to(idx.device)
        elif method == "divprune":
            g = F.normalize(f.mean(0), dim=0)
            sel = a_mmr(f, torch.ones(len(idx), device=f.device), k, first=int((f @ g).argmin()))
        elif method == "hst":
            importance = base_importance(f)
            if v != int(current) and kept_current is not None and len(kept_current) > 0:
                relevance = (f @ kept_current.T).max(1).values
                importance = importance * (alpha + (1 - alpha) * relevance)
            sel = a_mmr(f, importance, k)
        else:
            raise ValueError(f"token pruning method must be one of {METHODS}, got {method}")
        keep[idx[sel]] = True
        if v == int(current):
            kept_current = f[sel]
    return keep


def left_pack(keep: torch.Tensor):
    """keep (B, L) bool -> (index (B, L'), valid (B, L') bool): per row the kept positions in order, right-aligned
    (left padding, as the processor pads) to the longest row; padded slots point at position 0 and are invalid."""
    counts = keep.sum(1)
    length = int(counts.max())
    index = torch.zeros(keep.shape[0], length, dtype=torch.long, device=keep.device)
    valid = torch.zeros(keep.shape[0], length, dtype=torch.bool, device=keep.device)
    for b in range(keep.shape[0]):
        pos = keep[b].nonzero().squeeze(1)
        index[b, length - len(pos):] = pos
        valid[b, length - len(pos):] = True
    return index, valid


def gather_tokens(x: torch.Tensor, index: torch.Tensor, seq_dim: int = 1) -> torch.Tensor:
    """Gather along the sequence dim of x with a (B, L') index; the batch dim is the one right before seq_dim."""
    shape = [1] * x.dim()
    shape[seq_dim - 1], shape[seq_dim] = index.shape
    idx = index.view(shape).expand(*[index.shape[0] if d == seq_dim - 1 else index.shape[1] if d == seq_dim else s
                                     for d, s in enumerate(x.shape)])
    return torch.gather(x, seq_dim, idx)
