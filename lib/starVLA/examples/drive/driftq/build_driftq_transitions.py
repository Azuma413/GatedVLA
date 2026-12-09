"""Recorded AlpaSim plans + rollout metrics -> rewarded transitions (JSON lines) for framework.driftq.

    python examples/drive/driftq/build_driftq_transitions.py --record_dir <dir> --rollouts <wizard log dir> [...] \
        --out <transitions.jsonl> [--penalty collision_front=-5 --penalty collision_lateral=-5 --penalty offroad=-5]

record_dir: the driver's QwenDrivePIConfig.record_dir (<session_uuid>/<timestamp_us>.npz); --rollouts: wizard log
dirs whose rollouts/<clipgt>/<session_uuid>/metrics.parquet belong to those sessions. See driftq_transitions.py.
"""

import argparse
import json

import numpy as np

from starVLA.dataloader.driftq_transitions import DEFAULT_PENALTIES, build_transitions, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record_dir", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--penalty", action="append", default=None, help="metric=value, repeatable (default: front / "
                    "lateral collision and offroad at -5)")
    ap.add_argument("--reward_scale_m", type=float, default=10.0)
    args = ap.parse_args()
    penalties = DEFAULT_PENALTIES
    if args.penalty:
        penalties = {k: float(v) for k, v in (p.split("=") for p in args.penalty)}
    rows, stats = build_transitions(args.record_dir, args.rollouts, penalties, args.reward_scale_m)
    write_jsonl(rows, args.out)
    rewards = np.array([r["reward"] for r in rows]) if rows else np.zeros(1)
    stats.update(penalties=penalties, reward_mean=float(rewards.mean()), reward_min=float(rewards.min()),
                 reward_max=float(rewards.max()), done=int(sum(r["done"] for r in rows)))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
