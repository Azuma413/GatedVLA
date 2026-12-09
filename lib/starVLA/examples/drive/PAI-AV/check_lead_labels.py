"""Sanity check of the lead-object / TTC targets (pai_av_drive.lead_object) on real clips before a ttc run.

Prints label coverage and target distributions over random (clip, t0) samples, and draws BEV plots of a few samples
(boxes of every obstacle near t0 in the ego frame at t0, the driven path, the chosen lead) to check the frame
convention: a lead car must sit on the path ahead, and the path must follow the road the boxes line.

    python examples/drive/PAI-AV/check_lead_labels.py --data_root <PAI-AV> --out_dir <dir> [--num_samples 500]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from starVLA.dataloader.pai_av_drive import (  # noqa: E402
    US, ClipStore, DriveSampler, EgoTrack, LEAD_NAMES, _driven_path, lead_object, load_clip_table,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--num_samples", type=int, default=500)
    ap.add_argument("--num_plots", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    store = ClipStore(args.data_root)
    clips = load_clip_table(args.data_root, args.split)
    sampler = DriveSampler(state_horizon=5, action_horizon=25, action_mode="unicycle", state_mode="traj")
    rows, plotted, no_file = [], 0, 0
    for idx in rng.permutation(len(clips)):
        if len(rows) >= args.num_samples:
            break
        clip = clips.iloc[int(idx)]
        obs = store.obstacles(clip.clip_id, int(clip.chunk))
        if obs is None:
            no_file += 1
            continue
        try:
            track = EgoTrack(store.egomotion(clip.clip_id, int(clip.chunk)))
        except Exception:
            continue
        lo, hi = sampler.valid_range(track)
        if hi <= lo:
            continue
        t0 = float(rng.uniform(lo, hi))
        lead = lead_object(obs, track, t0)
        rows.append(lead)
        if plotted < args.num_plots and lead[1] > 0:
            plotted += 1
            _plot(out / f"lead_{plotted:02d}_{clip.clip_id[:8]}.png", obs, track, t0, lead)
    arr = np.array(rows)
    print(f"samples {len(arr)}, clips without obstacle labels skipped {no_file}")
    valid = arr[:, 0] > 0
    print(f"labelled (valid) {valid.mean():.1%}")
    v = arr[valid]
    lead = v[:, 1] > 0
    print(f"has_lead {lead.mean():.1%}")
    for k, name in enumerate(LEAD_NAMES[2:], start=2):
        q = np.percentile(v[lead, k], [5, 25, 50, 75, 95]) if lead.any() else []
        print(f"{name:12s} (lead) p5/25/50/75/95: " + " / ".join(f"{x:.2f}" for x in q))
    print(f"inv_ttc > 0.2 (TTC < 5 s) {np.mean(v[:, 4] > 0.2):.1%}, > 0.5 (TTC < 2 s) {np.mean(v[:, 4] > 0.5):.1%}")


def _plot(path, obs, track, t0, lead):
    t_det = obs["timestamp_us"].to_numpy(np.float64)
    near = np.abs(t_det - t0) <= 0.05 / US
    o = obs[near]
    td = t_det[near]
    pos = track._interp(track.xy, td)
    yaw = np.interp(td, track.t, track.yaw)
    cx, cy = o["center_x"].to_numpy(), o["center_y"].to_numpy()
    world = pos + np.stack([np.cos(yaw) * cx - np.sin(yaw) * cy, np.sin(yaw) * cx + np.cos(yaw) * cy], axis=1)
    xy = track.to_ego(world, t0)
    pts, _, _ = _driven_path(track, t0, 6.0, 90.0)
    fig, ax = plt.subplots(figsize=(5, 8))
    ax.plot(pts[:, 1], pts[:, 0], color="0.6", lw=6, alpha=0.4, label="driven path")
    for (x, y), (_, r) in zip(xy, o.iterrows()):
        ax.add_patch(plt.Rectangle((y - r.size_y / 2, x - r.size_x / 2), r.size_y, r.size_x, fill=False, lw=1))
        ax.text(y, x, str(r.label_class)[:4], fontsize=6)
    ax.add_patch(plt.Rectangle((-1.0, -1.0), 2.0, 4.9, color="tab:blue", alpha=0.5))
    ax.axhline(lead[2] + 3.9, color="tab:red", lw=1, label=f"lead rear: gap {lead[2]:.1f} m")
    ax.set_title(f"closing {lead[3]:.1f} m/s, 1/TTC {lead[4]:.2f}", fontsize=9)
    ax.set_xlim(25, -25)
    ax.set_ylim(-10, 90)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
