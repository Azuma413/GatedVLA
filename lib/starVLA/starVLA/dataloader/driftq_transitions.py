"""Rewarded transitions for Drift Q-Learning fine-tuning of QwenDrivePI (framework.driftq).

Two sources, one item format (the QwenDrivePI example keys plus ``reward`` / ``done`` / ``next``):

* AlpaSim rollouts recorded by the closed-loop driver (py123d_garage QwenDrivePIConfig.record_dir): one ``.npz`` per
  plan with the model inputs and the served (possibly exploration-shifted) normalised chunk. ``build_transitions``
  joins consecutive plans of a rollout with its ``metrics.parquet``:
      r = Δ(route progress in metres) / reward_scale_m + Σ penalty over the incidents in (t, t_next]
  where route progress = ``progress`` x the route length (``gt_dist_traveled_m``). The first incident (by default
  collision_front, collision_lateral, offroad; the AlpaSim score also stops there) ends the episode (done = 1, no next);
  plans after it are dropped, and the last plan of an incident-free rollout (no next observation) is dropped too.
* PAI-AV logs (expert): a random t0 of a training clip and t0 + dt as the next observation, r = the ego's path length
  over [t0, t0 + dt] / reward_scale_m, done = 0, ``meta["source"] = "expert"``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

US = 1e-6
DEFAULT_PENALTIES = {"collision_front": -5.0, "collision_lateral": -5.0, "offroad": -5.0}


def load_record(path: str) -> dict:
    """One recorded plan -> a QwenDrivePI example (image / state / target_xy / v0 / history_present / action)."""
    with np.load(path, allow_pickle=True) as z:
        frames = [Image.open(io.BytesIO(bytes(b))).convert("RGB") for b in z["frames"]]
        return {
            "image": frames,
            "state": z["state"].astype(np.float32),
            "target_xy": z["target_xy"].astype(np.float32),
            "v0": float(z["v0"]),
            "history_present": float(z["history_present"]),
            "action": z["action"].astype(np.float32),
            "meta": {"source": "sim", "timestamp_us": int(z["timestamp_us"]), "target_xy": z["target_xy"]},
        }


def _metrics_table(path: Path) -> pd.DataFrame:
    """metrics.parquet (long: name, timestamps_us, values) -> wide table sorted by time. AlpaSim stores the time as a
    128-bit integer, which pyarrow / pandas cannot read: polars (AlpaSim's own reader) is used when installed."""
    try:
        import polars as pl

        m = (pl.read_parquet(path, columns=["name", "timestamps_us", "values"])
             .with_columns(pl.col("timestamps_us").cast(pl.Int64)).to_pandas())
    except ImportError:
        m = pd.read_parquet(path, columns=["name", "timestamps_us", "values"])
    m["timestamps_us"] = m["timestamps_us"].astype(np.int64)
    w = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index()
    return w


def build_transitions(record_dir: str, rollout_roots: Iterable[str], penalties: Optional[Dict[str, float]] = None,
                      reward_scale_m: float = 10.0) -> tuple:
    """Recorded plans + rollout metrics -> (transition rows, stats). A row: {record, next (path or None), reward,
    done, session, clip}."""
    penalties = DEFAULT_PENALTIES if penalties is None else penalties
    metrics = {}
    for root in rollout_roots:
        for p in Path(root).rglob("metrics.parquet"):
            metrics[p.parent.name] = p  # rollouts/<clipgt>/<session_uuid>/metrics.parquet
    rows, stats = [], {"sessions": 0, "no_metrics": 0, "records": 0, "out_of_range": 0, "incidents": 0}
    for session in sorted(Path(record_dir).iterdir()):
        if not session.is_dir():
            continue
        recs = sorted(session.glob("*.npz"), key=lambda p: int(p.stem))
        if not recs:
            continue
        stats["sessions"] += 1
        stats["records"] += len(recs)
        if session.name not in metrics:
            stats["no_metrics"] += 1
            continue
        w = _metrics_table(metrics[session.name])
        ts = w.index.to_numpy()
        route_m = float(w["gt_dist_traveled_m"].max()) if "gt_dist_traveled_m" in w else 1.0
        progress_m = w["progress"].to_numpy() * route_m if "progress" in w else np.zeros(len(w))
        incident = np.zeros(len(w), dtype=bool)
        penalty_at = np.zeros(len(w))
        for name, value in penalties.items():
            if name in w:
                hit = w[name].fillna(0).to_numpy() > 0
                incident |= hit
                penalty_at += np.where(hit, value, 0.0)
        first = int(np.argmax(incident)) if incident.any() else None
        t_first = ts[first] if first is not None else None

        def at(t):  # last metrics row at or before t
            return int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1))

        rec_ts = [int(p.stem) for p in recs]
        if rec_ts[0] < ts[0] - 1e6 or rec_ts[-1] > ts[-1] + 1e6:
            stats["out_of_range"] += 1
        for i, (path, t) in enumerate(zip(recs, rec_ts)):
            if t_first is not None and t >= t_first:
                break
            t_next = rec_ts[i + 1] if i + 1 < len(recs) else None
            end = t_next if t_next is not None else t + int(0.5 / US)
            p0, p1 = progress_m[at(t)], progress_m[at(end)]
            reward = float(p1 - p0) / reward_scale_m
            if t_first is not None and t < t_first <= end:
                rows.append({"record": str(path), "next": None, "reward": reward + float(penalty_at[first]),
                             "done": 1.0, "session": session.name})
                stats["incidents"] += 1
                break
            if t_next is None:  # time limit: no next observation to bootstrap from
                break
            rows.append({"record": str(path), "next": str(recs[i + 1]), "reward": reward, "done": 0.0,
                         "session": session.name})
    stats["transitions"] = len(rows)
    return rows, stats


class SimTransitionDataset(Dataset):
    """Transitions written by build_transitions (JSON lines)."""

    def __init__(self, index_path: str):
        with open(index_path) as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        item = load_record(row["record"])
        item.update(reward=float(row["reward"]), done=float(row["done"]),
                    next=load_record(row["next"]) if row.get("next") else None)
        return item


class ExpertTransitionDataset(Dataset):
    """PAI-AV log transitions (t0 -> t0 + dt) from a PAIAVDriveDataset in train mode."""

    def __init__(self, drive_dataset, dt_s: float = 0.5, reward_scale_m: float = 10.0, max_retries: int = 10):
        self.ds, self.dt_s, self.reward_scale_m, self.max_retries = drive_dataset, dt_s, reward_scale_m, max_retries

    def __len__(self) -> int:
        return len(self.ds)

    def _build(self, row, rng) -> dict:
        from starVLA.dataloader.pai_av_drive import EgoTrack

        ds = self.ds
        track = EgoTrack(ds.store.egomotion(row.clip_id, int(row.chunk)))
        frame_ts = ds.store.frame_timestamps(row.clip_id, int(row.chunk))
        lo, hi = ds.sampler.valid_range(track, frame_ts)
        hi = hi - self.dt_s / US
        if hi <= lo:
            raise ValueError(f"{row.clip_id}: no valid t0")
        t0 = float(rng.uniform(lo, hi))
        t1 = t0 + self.dt_s / US
        item = ds._build(row.clip_id, int(row.chunk), t0, rng)
        nxt = ds._build(row.clip_id, int(row.chunk), t1, rng)
        tq = np.linspace(t0, t1, 11)
        path_m = float(np.linalg.norm(np.diff(track._interp(track.xy, tq), axis=0), axis=1).sum())
        for ex in (item, nxt):
            ex["target_xy"] = ex["meta"]["target_xy"]
            ex["history_present"] = 1.0
            ex["meta"]["source"] = "expert"
        item.update(reward=path_m / self.reward_scale_m, done=0.0, next=nxt)
        return item

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        last = None
        for attempt in range(self.max_retries):
            row = self.ds.clips.iloc[i if attempt == 0 else int(rng.integers(len(self.ds.clips)))]
            try:
                return self._build(row, rng)
            except Exception as e:  # corrupt / too-short clip: another one
                last = e
        raise RuntimeError(f"no expert transition after {self.max_retries} attempts: {last}")


class MixedTransitionDataset(Dataset):
    """Simulated transitions, each replaced by an expert one with probability ``expert_fraction``."""

    def __init__(self, sim: Optional[Dataset], expert: Optional[Dataset], expert_fraction: float):
        if sim is None and expert is None:
            raise ValueError("driftq needs simulated and / or expert transitions")
        self.sim, self.expert = sim, expert
        self.expert_fraction = 1.0 if sim is None else (0.0 if expert is None else float(expert_fraction))

    def __len__(self) -> int:
        return len(self.sim) if self.sim is not None else len(self.expert)

    def __getitem__(self, i: int) -> dict:
        if self.expert is not None and float(torch.rand(())) < self.expert_fraction:
            return self.expert[int(torch.randint(0, len(self.expert), (1,)))]
        return self.sim[i]


def driftq_dataset(dq_data: dict, drive_dataset=None) -> MixedTransitionDataset:
    """datasets.vla_data.driftq: {transitions: <jsonl or list>, expert_fraction, dt_s, reward_scale_m}."""
    paths = dq_data.get("transitions") or []
    paths = [paths] if isinstance(paths, str) else list(paths)
    sim = None
    if paths:
        sims = [SimTransitionDataset(p) for p in paths]
        sim = sims[0] if len(sims) == 1 else torch.utils.data.ConcatDataset(sims)
    frac = float(dq_data.get("expert_fraction", 0.25))
    expert = None
    if drive_dataset is not None and (frac > 0 or sim is None):
        expert = ExpertTransitionDataset(drive_dataset, float(dq_data.get("dt_s", 0.5)),
                                         float(dq_data.get("reward_scale_m", 10.0)))
    return MixedTransitionDataset(sim, expert, frac)


def write_jsonl(rows: List[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
