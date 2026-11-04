"""Inference latency of a QwenDrivePI checkpoint per stage, batch 1, on eval samples:
preprocess (resize + processor) | vision encoder | LLM prefill | projection to the DiT | DiT sampling | total,
optionally with config overrides applied at inference (e.g. token pruning of a trained policy), and for a gated
policy the DiT sampling with the image tokens outside the top-k of the mask physically removed from its keys / values
(dit_gather_*; same output as the -inf bias, shorter attention).

    python examples/drive/PAI-AV/benchmark_latency.py --ckpt <checkpoint dir> --out <json> \
        [--set framework.drive.token_pruning.method=hst framework.drive.token_pruning.keep_ratio=0.2] [--n 30]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.dataloader.pai_av_drive import DriveSampler, Normalizer, PAIAVDriveDataset
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.modules.vlm.token_pruning import gather_tokens, left_pack
from starVLA.training.train_drive import load_weights


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()


class StageTimer:
    """Wall time of module forwards / wrapped methods, synchronised on the device at entry and exit."""

    def __init__(self, device):
        self.device, self.times, self.handles = device, {}, []

    def hook(self, module, name):
        def pre(*_):
            synchronize(self.device)
            module._t0 = time.perf_counter()

        def post(*_):
            synchronize(self.device)
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - module._t0

        self.handles += [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]

    def wrap(self, obj, attr, name):
        fn = getattr(obj, attr)

        def timed(*args, **kwargs):
            synchronize(self.device)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            synchronize(self.device)
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - t0
            return out

        setattr(obj, attr, timed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], help="OmegaConf dotlist overrides of the checkpoint's config")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    device = pick_device(args.device)

    cfg = OmegaConf.merge(OmegaConf.load(f"{args.ckpt}/config.yaml"), OmegaConf.from_dotlist(args.set))
    cfg.framework.drive.diagnostics = False  # timing of the policy itself: no probes / controls
    cfg.framework.eye_gate.eval_controls = False
    model = build_framework(cfg)
    load_weights(model, args.ckpt)
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    d = cfg.datasets.vla_data
    stats = json.load(open(d.stats_path))
    sampler = DriveSampler(**{k: v for k, v in stats["sampler"].items() if k in DriveSampler.__init__.__code__.co_varnames})
    samples = json.load(open(d.eval_index_path))[: args.n + args.warmup]
    ds = PAIAVDriveDataset(d.data_root, Normalizer(stats), samples=samples, sampler=sampler,
                           current_image_pixels=int(cfg.framework.drive.current_image_pixels),
                           history_image_pixels=int(cfg.framework.drive.history_image_pixels))

    timer = StageTimer(device)
    vm = model.qwen_vl_interface.model.model
    timer.hook(vm.visual, "vision_encoder")
    timer.hook(vm.language_model, "llm_prefill")
    timer.wrap(model, "_prepare_inputs", "preprocess_images")
    timer.wrap(model.qwen_vl_interface, "build_qwenvl_inputs", "preprocess_processor")
    timer.wrap(model, "_project_hidden", "projection")
    timer.wrap(model.action_model, "predict_action", "dit_sampling")

    rows, gather_rows = [], []
    for k in range(len(ds)):
        item = ds[k]
        timer.times = {}
        synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            model.predict_action([item])
        synchronize(device)
        row = dict(timer.times, total=time.perf_counter() - t0)
        if model.gate_enabled and not (model.vlm_keep or model.s2_input):
            gather_rows.append(dit_gather(model, item, device))
        if k >= args.warmup:
            rows.append(row)
        print(k, {n: f"{v * 1e3:.1f}" for n, v in row.items()}, flush=True)

    summary = {"device": str(device), "ckpt": args.ckpt, "overrides": args.set, "n": len(rows),
               "ms_mean": {n: 1e3 * float(np.mean([r.get(n, 0.0) for r in rows])) for n in rows[0]},
               "ms_std": {n: 1e3 * float(np.std([r.get(n, 0.0) for r in rows])) for n in rows[0]}}
    if gather_rows:
        g = gather_rows[args.warmup:]
        summary["dit_gather_ms_mean"] = {n: 1e3 * float(np.mean([r[n] for r in g])) for n in g[0] if n.endswith("_s")}
        summary["dit_gather_keys"] = {n: float(np.mean([r[n] for r in g])) for n in g[0] if n.endswith("_keys")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


@torch.inference_mode()
def dit_gather(model, item, device) -> dict:
    """DiT sampling time with every key / value (mask as -inf bias) vs only the top-k image tokens of the mask kept
    (removal_keep or budget per frame) + the text tokens, gathered into a shorter sequence."""
    imgs, ins, state = model._prepare_inputs([item])
    vl, attn, gi = model._encode_vl_hidden_states(imgs, ins)
    dtype = model._head_dtype()
    target = model._gate_target([item], attn.device)
    if target is not None:
        gi["target"] = target
    vl = [h.to(dtype) for h in vl]
    st = torch.as_tensor(state, device=attn.device, dtype=dtype) if state is not None else None
    if st is not None and model.target_flag:
        st = model._flag_state(st, torch.ones(st.shape[0], device=attn.device))
    keep = model._topk_keep(model._gate_keep(gi, attn), gi["view_ids"])
    noise = torch.randn((1, model.action_horizon, model.action_model.action_dim), device=attn.device, dtype=dtype)
    out = {}
    for name, embs, mask in (("full", vl, model._cross_attention_bias(attn, keep, dtype)),
                             ("gathered", *gathered(vl, attn, keep, dtype, model))):
        synchronize(device)
        t0 = time.perf_counter()
        model.action_model.predict_action(embs, st, encoder_attention_mask=mask, noise=noise)
        synchronize(device)
        out[f"{name}_s"] = time.perf_counter() - t0
        out[f"{name}_keys"] = float(mask.shape[1])
    return out


def gathered(vl, attn, keep, dtype, model):
    index, valid = left_pack(attn & (keep > 0))
    bias = model._cross_attention_bias(valid, torch.gather(keep, 1, index), dtype)
    return [gather_tokens(h, index) for h in vl], bias


if __name__ == "__main__":
    main()
