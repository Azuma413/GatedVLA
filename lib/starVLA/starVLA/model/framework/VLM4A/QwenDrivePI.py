# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""
QwenDrivePI Framework
A pi-style driving policy: Qwen-Drive-1.0 VLM (Qwen3.5-4B) + layer-wise flow-matching action expert.

Architecture
────────────
- VLM: ``Qwen/Qwen-Drive-1.0-4B`` (driving-pretrained Qwen3.5-4B, 32 layers, hidden 2560).
  Input is the front camera only: ``[front_{t-k}, ..., front_{t-1}, front_t]`` plus a fixed
  prompt.  Following Qwen-Drive, the current frame gets a large pixel budget and history
  frames a small one.
- Action expert: layer-wise DiT (as in QwenPI_v3).  Each VLM layer is projected
  (LayerNorm + Linear) to the expert width (1024) and the DiT interleaves cross-attention
  to the VLM layers with self-attention over ``[proprio tokens | future tokens | action tokens]``,
  so actions attend to both the scene and the ego state (pi0 / DriveMoE style).

Proprio / output design (follows DriveMoE DrivePi0, Thinklab-SJTU/DriveMoE)
───────────────────────────────────────────────────────────────────────────
- state  : (state_horizon=5, state_dim=10) ego history at 10 Hz, frames ``[t-4 .. t]``, per step
           ``[speed(1), acceleration(3), angular_velocity(3), heading_rel(1), target_x(1), target_y(1)]``.
           heading is relative to the current yaw; the target point is in the current ego frame.
           Each step is one token (MLP + learned step position embedding) fed to the action expert,
           not to the VLM.
- action : (action_horizon=10, action_dim=2) ego-frame (x forward, y lateral) waypoints at 10 Hz,
           ``t+0 .. t+9``, absolute positions in the current ego frame (not deltas).
- Both are min-max normalised to [-1, 1] with 1st/99th percentiles (starVLA ``q01/q99`` stats);
  sampled actions are not clamped (turns and fast driving exceed the 1st/99th percentiles).
- Flow matching: Beta(1.5, 1) time sampling with s=0.999, MSE on velocity, 10 Euler steps at inference.

Optional visual evidence gate (``framework.eye_gate``, EyePolicy / See Less style)
─────────────────────────────────────────────────────────────────────────────────
A gate MLP (shared by the frames, which all come from the front camera) reads the VLM final-layer hidden
of each visual token ``h_p`` and the mean of the
text-token hidden states ``q`` and predicts ``m_p = σ(MLP([h_p, q, h_p ⊙ q]) / τ)``. ``log m_p`` is added to the
action expert's cross-attention logits on that visual token in every cross-attention block (the VLM itself is
unchanged; text tokens stay visible). Loss: ``L_gated + λ_full·L_full + λ_budget·Σ_v (mean_p m_p − ρ)² − λ_MI·Σ_v I_v
+ β·mean_p ℓ_p²`` with ``L_full`` the same flow-matching sample without the gate (each term optional).
Inference uses the gated path.

``I_v = mean_p [H(E_x m_p) − E_x H(m_p)]`` (binary entropy H, expectation over the global batch) is the mutual
information between the observation and a keep decision b_p ~ Bernoulli(m_p). It is 0 for any mask that does not
depend on the input (uniform, or a fixed spatial pattern), which ``log m`` biases leave free under the softmax.
The gate output layer is randomly initialised: at an input-independent mask the gradient of I is exactly 0.

Optional decision anchors (``framework.anchor``, AnchorVLA DAAR + DARF, modified)
──────────────────────────────────────────────────────────────────────────────────
A k-means codebook of K trajectory-pattern anchors (``prepare_paiav.py --num_anchors``). A learned query token is
appended to the prompt; an MLP on its VLM output predicts K anchor logits, trained with AnchorVLA's soft target
over the nearest anchors (Eq. 3-6). The reference trajectory is the softmax-weighted mean of the top-N anchors
(``reference: soft``; differentiable, so the flow loss also reaches the logits) or the top-1 anchor
(``reference: hard``). The DiT generates the residual ``(τ − reference) / σ_r`` by flow matching (DARF); the
reference enters every DiT block as a per-step query bias. Stage 1 trains only the classifier path
(prediction = reference); stage 2 adds the residual flow loss. No top-M candidates / confidence branch.
"""

from contextlib import nullcontext
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config, populate_layerwise_dit_cfg
from starVLA.model.modules.action_space.unicycle import unicycle_rollout
from starVLA.model.modules.action_model.LayerwiseFM_ActionHeader import LayerwiseFlowmatchingActionHead, get_action_model
from starVLA.model.modules.action_model.attention_probe import CrossAttentionProbe
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY


@dataclass
class QwenDrivePIDefaultConfig:
    """QwenDrivePI framework default parameters (YAML ``framework:`` keys override these)."""

    name: str = "QwenDrivePI"

    # === VLM backbone (Qwen-Drive-1.0 / Qwen3.5) ===
    qwenvl: dict = field(
        default_factory=lambda: {
            # HF hub id or local snapshot of Qwen-Drive-1.0 (must contain "Qwen-Drive" to be routed here)
            "base_vlm": "Qwen/Qwen-Drive-1.0-4B",
            "attn_implementation": "sdpa",
            "vl_hidden_dim": 2560,  # auto-overridden at runtime from the loaded VLM
            "num_vl_layers": 32,  # auto-overridden at runtime from the loaded VLM
        }
    )

    # === Driving-specific inputs ===
    drive: dict = field(
        default_factory=lambda: {
            # Fixed instruction (DriveMoE uses "predict trajectory"); a per-sample "lang" overrides it.
            "prompt": "predict trajectory",
            # Pixel budgets from Qwen-Drive config.json (current: 1280x720, history: 544x320).
            "current_image_pixels": 921600,
            "history_image_pixels": 174080,
            # Qwen3.5 vision: patch 16 x spatial merge 2 -> one token per 32x32 pixels.
            "image_factor": 32,
            # Optional clamp of sampled (normalised) actions to [-action_clip, action_clip]. Off: q01/q99 are
            # pooled over all waypoints, so a clamp at 1 cuts lateral offsets beyond ~3 m and forward beyond ~69 m.
            "action_clip": None,
            # VLM input order [text, images] instead of [images, text]: every visual token is computed with the
            # instruction (speed / target point) in context, and the text tokens do not see the images.
            "text_first": False,
            # Cross-attention of the action expert reads the visual tokens only (text / template tokens masked), so
            # the expert gets the scene and the instruction only through the (gated) visual tokens.
            "dit_visual_only": False,
            # Target point in the DiT state (traj state with state_target_point, target_x / target_y as the last two
            # data channels): target_flag appends a presence channel (1 = target given), so that a dropped target
            # (columns zeroed, flag 0) is not mistaken for a real one; set action_model.state_dim to the data channels
            # + 1. target_dropout: probability per training sample that the target is dropped on the ungated path.
            "target_flag": False,
            "target_dropout": 0.0,
            # Ego-history dropout (ChauffeurNet's past motion dropout; traj state [x, y, heading_rel, speed, acc_lon,
            # target_x, target_y]): history_flag appends a second presence channel (after the target flag); with it,
            # history_dropout is the probability per training sample that the past steps (x, y, heading_rel, speed
            # before t0) and acc_lon (all steps) are zeroed. The current speed (t0) is always kept. Inference: history
            # given; the eval control "nohistory" runs without it.
            "history_flag": False,
            "history_dropout": 0.0,
            # Training: drop the target point where it is the clip's last recorded position (closer than the
            # dataset's target_distance) - it then marks where the ego ends up (14.5 % of training samples, ~70-80 %
            # of the stops), which a route target point at deployment never does.
            "drop_fallback_target": False,
            # Per-channel standardisation (running statistics over tokens, separate for image and text tokens) of the
            # VLM hidden states before the DiT projectors. Without it the image tokens' hidden is ~100% a component
            # shared by all tokens (massive-activation channels), which the projector's LayerNorm keeps: every image
            # token gives the DiT the same key / value and the cross-attention is uniform (the image is unused).
            "standardize_vl_hidden": False,
            # Action head objective: "flow" (flow matching, sampled with num_inference_timesteps Euler steps) or
            # "regress" (the same DiT read deterministically: input x = 0 at t = 0, MSE to the action; one step).
            "head_objective": "flow",
            # Diagnostics (no effect on the policy): detached probes on the DiT inputs (attention-pooled projected VLM
            # features of 3 cross blocks -> final lateral offset, lateral at 1.5 s, final heading), per-dimension
            # losses, and in eval the DiT cross-attention statistics over the image tokens, the image-token feature
            # diversity and a black-frame (noimage) control.
            "diagnostics": False,
            # Visual-token pruning between the vision encoder and the LLM (the sequence is shortened, so the VLM
            # prefill gets cheaper; see modules/vlm/token_pruning.py): method none / hst / divprune / random,
            # keep_ratio = share of the current frame's image tokens kept, history_keep_ratio = share of each history
            # frame's (null: keep_ratio), alpha = HST's weight of the base importance against the history relevance.
            # Applies in training and inference, so a trained policy can also be evaluated with it (training-free).
            "token_pruning": {"method": "none", "keep_ratio": 1.0, "history_keep_ratio": None, "alpha": 0.5},
            # How a cross-attention block of the DiT reads the VLM (Faster-WAM, arXiv 2608.04404): "none" = the deepest
            # VLM layer of its interval; "interval" = softmax-weighted sum (learned weights per block, uniform at
            # init) of every VLM layer of its interval (Interval KV-Fusion), each projected by the block's projector
            # (the DiT's K / V projections are linear, so this is the weighted sum of the layers' K / V). The interval
            # of the cross block at DiT depth i is VLM layers [i, i + stride - 1] (stride: see
            # diffusion_model_cfg.cross_attention_stride).
            "layer_fusion": "none",
        }
    )

    # === Visual evidence gate on the action expert's view of the VLM visual tokens (EyePolicy) ===
    eye_gate: dict = field(
        default_factory=lambda: {
            "enabled": False,
            # "learned": gate MLP. Controls with the same keep ratio `budget`:
            # "uniform": m = budget for every token; "random": m ~ Bernoulli(budget) per token;
            # "random_scores": the budgeted mask of i.i.d. N(0, 1) scores, drawn anew per forward (same value
            # distribution as a learned budgeted mask, no selection; with scheme three_path: paths A and B only).
            "mode": "learned",
            "hidden_dim": 256,
            "temperature": 1.0,
            # Initial σ(ℓ) (bias of the gate output). Under log m attention biases a uniform m is, up to the
            # text tokens, the ungated model for any value, so start at the budget where σ' is larger.
            "init_keep": 0.2,
            "budget": 0.2,  # ρ, target mean of m per frame
            "budget_loss_weight": 0.1,
            "full_loss_weight": 1.0,  # weight of the ungated loss; 0 skips it
            "mi_loss_weight": 0.0,  # λ_MI, weight of −I(m; x)
            "logit_l2_weight": 0.0,  # β, weight of mean ℓ² over the visual tokens' gate logits
            # Per-channel standardisation of the gate inputs (removes the VLM's massive-activation channels).
            "standardize_inputs": True,
            # "sigmoid": m = σ(ℓ/τ) (EyePolicy). "budgeted": m = σ(b + contrast·z), z = ℓ standardised per frame and b
            # set so that mean m = budget (see budgeted_keep); use with budget_loss_weight 0.
            "parameterization": "sigmoid",
            "contrast": 2.0,
            # Loss of the gated path. "flow": flow matching against the ground truth. "distill": ‖v_gated − sg(v_full)‖²
            # with the same noise and t, so the part both paths solve from the ego state cancels.
            "gated_loss": "flow",
            # What the gated-path loss updates. "all": VLM, DiT and gate. "gate_dit": DiT and gate (VLM features and
            # the gate input detached). "gate": the gate only (DiT gradients of this loss are dropped by the trainer,
            # see ``gate_loss`` in the output).
            "gated_grad": "all",
            # Centre the gate's visual input per token position (h_p − μ_p, EMA over the data): a mask that depends
            # only on the position (e.g. row stripes) is then impossible. Needs a fixed token grid.
            "position_center": False,
            # Gate query q: "text" (mean of the text-token hidden) or "target" (MLP embedding of the navigation target
            # point (x, y) / target_scale, read from the sample's meta["target_xy"]), "target_speed" (+ v0 / speed_scale)
            # or "target_state" (+ the flattened normalised ego state the DiT gets, without its target columns).
            "query": "text",
            "target_scale": 25.0,
            # "standard": losses above. "textdrop": per step (all from one VLM forward)
            #   ② ungated, all tokens (text visible)                -> teacher v_ref (no gradient)
            #   ③ gated (m), text tokens hidden from the DiT        -> ‖v③ − v_ref‖², updates the gate only
            #   ④ gated (m fixed), all tokens                       -> flow matching, updates VLM + DiT
            # Inference uses ④ (gated, all tokens).
            # "vlm_keep": the mask acts inside the VLM (see modules/vlm/visual_keep.py) from the image embeddings
            #   (gate input: pre-LLM image-token embeddings + query) and on the DiT cross-attention. Per step, from one
            #   vision-encoder pass:
            #   A-full   VLM + DiT ungated                                   -> L_full     (VLM, DiT)
            #   A-gated  keep = m in the VLM and log m on the DiT            -> L_gated    (gate, VLM, DiT)
            #   B        tokens with m < tau removed (keep 0), others 1      -> L_removed  (VLM, DiT); inference path
            #   tau ramps linearly from 0 to removal_threshold over removal_warmup_steps.
            "scheme": "standard",
            "removal_threshold": 0.1,
            "removal_warmup_steps": 2000,
            "speed_scale": 20.0,  # query "target_speed": [x / target_scale, y / target_scale, v0 / speed_scale]
            "position_slots": 2048,  # buffer size for μ_p (>= visual tokens per sample)
            # three_path: which path trains the gate. "C": gated without the target, gate only (the design);
            # "B": the inference path (gated, target given) trains gate and DiT together, no path C (ablation).
            "gate_path": "C",
            # DiT-side token removal: "topk" keeps per frame the ceil(removal_keep * N) tokens with the largest keep
            # value (soft value kept, the others removed from the cross-attention: bias -inf) on the gated paths and
            # in inference. removal_keep null: budget.
            "dit_removal": "none",
            "removal_keep": None,
            # scheme "s2_input" (See Less, Specify More, arXiv 2606.02735): the gate reads the image-token embeddings
            # before the LLM (+ query) and scales them, z' = (gate_floor + (1 - gate_floor) m) z; the LLM and DiT
            # then run unmasked on z'. Loss L_full (ungated) + gated_loss_weight L_gated (flow matching, every
            # module) + budget_loss_weight Σ_v (mean m_v - budget)^2, m = σ(ℓ / τ) with τ annealed linearly from
            # temperature to temperature_final over temperature_anneal_steps training steps. Inference: gated.
            "gate_floor": 0.1,
            "gated_loss_weight": 1.0,
            "temperature_final": None,
            "temperature_anneal_steps": 0,
            # vlm_keep eval: also predict without removal, with a random mask of the same size and with the mask of
            # the left / right mirrored target (eval/full/*, eval/random/*, eval/mirror/*).
            "eval_controls": False,
        }
    )

    # === Lead-object / time-to-collision readout of the action expert (``ttc``) ===
    # A head on the DiT's future tokens (mean over the tokens -> MLP) predicts the dataset's lead-object targets
    # (datasets.vla_data.lead_labels; pai_av_drive.lead_object): has_lead (BCE), gap / max_range and closing / 10 m/s
    # (on samples with a lead) and 1/TTC (all samples). The action tokens self-attend to the future tokens, so the
    # policy itself has to carry the lead object's distance and closing speed, read from the image through the
    # cross-attention. With eye_gate.scheme three_path the loss is added on the paths listed in ``paths``:
    #   A  ungated, VLM + DiT (+ head)          B  inference path, DiT (mask fixed)
    #   C  gated without target, gate only (added to gate_loss; its DiT gradients are dropped by the trainer), so the
    #      mask is trained to keep what the frozen expert needs for the lead object.
    # Inference returns the prediction of the main path as ``lead_pred`` [p_lead, gap_m, closing_mps, inv_ttc].
    ttc: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "loss_weight": 0.1,
            "hidden_dim": 256,
            "max_range_m": 80.0,  # gap normalisation, = lead_object's max_range_m
            "paths": ["A", "B", "C"],
        }
    )

    # === Drift Q-Learning fine-tuning (``driftq``, DriftQL arXiv 2606.00350, offline RL on rewarded transitions) ===
    # Actor: the action expert as a one-step generator a = f(s, ε) = ε + v(ε, t = 0) (the flow head's first Euler step
    # with dt = 1; set action_model.num_inference_timesteps 1 so inference samples the same map). The action is the
    # whole chunk (action_horizon x action_dim, normalised), the transition the replanning interval.
    # Actor loss  α·L_drift + L_Q  (Eq. 11-12):
    #   L_drift = mean_i ‖a_i − sg(a_i + V(a_i))‖², V(a_i) = (a⁺ − a_i) − Σ_{k≠i} w_ik (a_k − a_i),
    #   w_i· = softmax_{k≠i}(−‖a_i − a_k‖² / (2 τ_d² d_a)), N = num_samples actions per state, a⁺ the dataset action;
    #   L_Q = −mean_i ½ (Q₁ + Q₂)(s, a_i) with the critics' parameters held fixed (the gradient reaches the actor only).
    # Critic: clipped double Q (two independent critics), y = r + γ (1 − done) min_j Q'_j(s', f(s', ε')), Polyak targets.
    # The critic reads the VLM's final hidden states (attention pooling with learned queries, ungated, no gradient into
    # the VLM), the DiT state (flags included) and the chunk. With actor_grad_to_gate the actor runs on the gated
    # inference path with the mask's gradient on, so L_Q trains the mask: tokens are kept when they change the value.
    # The VLM (and its projectors) run without gradient (freeze_vlm). Batches carry reward / done / next (see
    # dataloader/driftq_transitions.py).
    driftq: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "num_samples": 16,  # N generated chunks per state (paper default 32)
            "alpha": 10.0,  # weight of L_drift (paper: tuned per task, 3 .. 4500)
            "drift_temp": 0.5,  # τ_d of the repulsion kernel (paper default)
            "drift_clip": None,  # clip of the drift target in the normalised action space (paper: [-1, 1]); null: none
            "drift_on": "all",  # "all" samples or "expert" (PAI-AV logs) only get the drift (attraction) term
            "q_normalize": False,  # L_Q / mean|Q| (TD3+BC); the paper does not normalise
            "gamma": 0.95,  # discount per transition (0.5 s replanning: ~10 s horizon)
            "tau": 0.005,  # Polyak rate of the target critics
            "critic_hidden": 512,
            "critic_layers": 4,
            "critic_queries": 4,
            "critic_loss_weight": 1.0,
            # Training steps with L_Q off (drift + critic only): the flow head's one-step map starts far from the data
            # (it was trained for num_inference_timesteps Euler steps), and the critics start untrained.
            "q_warmup_steps": 1000,
            "actor_grad_to_gate": True,
            "freeze_vlm": True,
        }
    )

    # === Decision anchors (AnchorVLA-style, see module docstring) ===
    anchor: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "path": None,  # anchors.npz from prepare_paiav.py --num_anchors
            "stage": 2,  # 1: anchor classifier only; 2: + residual flow
            "query_token": "<|quad_start|>",  # unused special token whose embedding is replaced by a learned query
            "classifier_hidden": 1024,
            "target_top_n": 8,  # soft target over the nearest anchors (AnchorVLA Eq. 4)
            "target_gamma": 1.0,  # metres
            "reference": "soft",  # soft: softmax-weighted mean of top-N anchors; hard: top-1 anchor
            "reference_top_n": 6,
            "reference_temperature": 1.0,
            "cls_loss_weight": 1.0,
            "flow_loss_weight": 1.0,
            "flow_loss": "l1",  # AnchorVLA Eq. 11
        }
    )

    # === Action expert (layer-wise flow-matching DiT) ===
    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "LayerwiseFM",
            "action_dim": 2,
            "action_horizon": 10,
            "state_dim": 10,
            "state_horizon": 5,
            "repeated_diffusion_steps": 4,
            "num_inference_timesteps": 10,
            "add_pos_embed": True,
            "max_seq_len": 1024,
            "num_target_vision_tokens": 32,
            "noise_beta_alpha": 1.5,
            "noise_beta_beta": 1.0,
            "noise_s": 0.999,
            "num_timestep_buckets": 1000,
            "diffusion_model_cfg": {
                "action_dit_hidden_dim": 1024,
                "dropout": 0.2,
                "final_dropout": True,
                # Odd layers self-attend over [state | future | action] tokens so that actions see the
                # ego state; even layers cross-attend to the corresponding VLM layer.
                "interleave_self_attention": True,
                # Cross-attention at every stride-th DiT block (the others self-attend); null: 2 with interleaving,
                # else 1. 4 = Faster-WAM's SparseMoT stride: with 32 VLM layers the cross blocks read layers 3, 7, ...,
                # 31, Qwen3.5's softmax-attention layers.
                "cross_attention_stride": None,
                "norm_type": "ada_norm",
                "positional_embeddings": None,
                "attention_head_dim": 64,
            },
        }
    )


class StateTokenEncoder(nn.Module):
    """One token per proprio history step: shared MLP + learned step embedding."""

    def __init__(self, mlp: nn.Module, state_horizon: int, hidden_dim: int):
        super().__init__()
        self.mlp = mlp
        self.step_embedding = nn.Parameter(torch.zeros(1, state_horizon, hidden_dim))
        nn.init.normal_(self.step_embedding, mean=0.0, std=0.02)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = self.mlp(state)  # (B, T_state, D)
        return x + self.step_embedding[:, -x.shape[1] :].to(x.dtype)


class ChannelStandardizer(nn.Module):
    """Per-channel (x − μ_c) / σ_c with running statistics (no affine, no gradient through the statistics).

    The VLM's final hidden has a few near-constant "massive activation" channels (e.g. channel 0 ≈ 45× the RMS,
    shared by visual and text tokens). Under RMSNorm alone they dominate the gate input (and h⊙q squares them),
    so the gate output is input-independent. Standardising each channel removes their constant part and puts the
    token-varying part of every channel on the same scale. The statistics are an EMA updated in training and used in
    both training and eval; before the first update the current input's statistics are used.
    """

    def __init__(self, width: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, W) tokens."""
        x = x.float()
        with torch.no_grad():
            mean, var = x.mean(0), x.var(0, unbiased=False)
            if self.training:
                if bool(self.initialized):
                    self.mean.lerp_(mean, self.momentum)
                    self.var.lerp_(var, self.momentum)
                else:
                    self.mean.copy_(mean)
                    self.var.copy_(var)
                    self.initialized.fill_(True)
            if bool(self.initialized):
                mean, var = self.mean, self.var
        return (x - mean) / torch.sqrt(var + self.eps)


class PooledProbe(nn.Module):
    """Diagnostic probe: attention pooling over the image tokens of one DiT input, then an MLP to 3 targets."""

    def __init__(self, width: int, hidden: int = 256, outputs: int = 3):
        super().__init__()
        self.score = nn.Linear(width, 1)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, outputs))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B, L, W), mask (B, L) bool -> (B, outputs)."""
        x = x.to(self.score.weight.dtype)  # parameters may be bf16 under FSDP mixed precision
        w = self.score(x).float().squeeze(-1).masked_fill(~mask, float("-inf")).softmax(-1)
        return self.mlp((w[..., None] * x.float()).sum(1).to(x.dtype)).float()


class DriftCritic(nn.Module):
    """Q(s, a): attention pooling (learned queries) over the VLM's final hidden states + the flattened DiT state and
    action chunk -> MLP (LayerNorm + GELU, as DriftQL / FQL) -> scalar."""

    def __init__(self, vl_width: int, state_size: int, action_size: int, hidden: int = 512, layers: int = 4,
                 queries: int = 4, heads: int = 8):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(vl_width), nn.Linear(vl_width, hidden))
        self.queries = nn.Parameter(torch.randn(queries, hidden) * 0.02)
        self.pool = nn.MultiheadAttention(hidden, heads, batch_first=True)
        dims = [queries * hidden + state_size + action_size] + [hidden] * layers
        mlp = []
        for a, b in zip(dims[:-1], dims[1:]):
            mlp += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
        self.mlp = nn.Sequential(*mlp, nn.Linear(hidden, 1))

    def features(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """VLM hidden (B, L, W), valid mask (B, L) bool -> pooled (B, queries · hidden)."""
        kv = self.proj(hidden.to(self.proj[1].weight.dtype))
        q = self.queries[None].expand(kv.shape[0], -1, -1).to(kv.dtype)
        pooled, _ = self.pool(q, kv, kv, key_padding_mask=~mask, need_weights=False)
        return pooled.flatten(1)

    def forward(self, feats: torch.Tensor, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """feats (B, F) from ``features``, state (B, T, S), action (B, H, A) -> Q (B,)."""
        dtype = self.mlp[0].weight.dtype
        x = torch.cat([feats.to(dtype), state.flatten(1).to(dtype), action.flatten(1).to(dtype)], dim=1)
        return self.mlp(x).squeeze(-1).float()


def drift_loss(actions: torch.Tensor, data_action: torch.Tensor, temp: float, clip: Optional[float] = None) -> torch.Tensor:
    """DriftQL's single-positive drifting loss (Eq. 6-11). actions (B, N, D) generated, data_action (B, D) -> (B,)
    mean over the N samples of ‖a_i − sg(a_i + V(a_i))‖²."""
    a = actions.float()
    with torch.no_grad():
        n, d = a.shape[1], a.shape[2]
        diff = a[:, None, :, :] - a[:, :, None, :]  # [b, i, k] = a_k − a_i
        logits = -(diff**2).sum(-1) / (2.0 * temp**2 * d)
        logits = logits.masked_fill(torch.eye(n, dtype=torch.bool, device=a.device), float("-inf"))
        w = logits.softmax(-1) if n > 1 else torch.zeros_like(logits)  # (B, N, N), row i over k ≠ i
        v_neg = (w[..., None] * diff).sum(2)
        v_pos = data_action.float()[:, None, :] - a
        target = a + v_pos - v_neg
        if clip is not None:
            target = target.clamp(-clip, clip)
    return ((a - target) ** 2).sum(-1).mean(1)


class ViewGate(nn.Module):
    """Gate head ``ℓ_p = W2·swish(W1·[h_p, q, h_p⊙q])`` over RMS-normalised hidden states (EyePolicy's
    ``ViewGate``). EyePolicy uses one per camera; here all frames come from the same camera and share one.

    With ``standardize`` the visual-token hidden h and each text-token hidden are first standardised per channel
    (``ChannelStandardizer``, separate statistics for visual and text tokens); q is the mean of the standardised
    text tokens."""

    def __init__(self, width: int, hidden_dim: int, init_keep: float, standardize: bool = True,
                 position_slots: int = 0, momentum: float = 0.01, target_query: int = 0):
        super().__init__()
        # target_query: q is an embedding of the (scaled) navigation target point (x, y) instead of the mean of the
        # text-token hidden states.
        self.target_embed = (
            nn.Sequential(nn.Linear(int(target_query), hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, width))
            if target_query else None
        )
        # Per-position centring (position_slots > 0): h_p − μ_p with μ_p an EMA of the hidden at visual-token position
        # p over the data. The token grid is fixed, so this removes everything shared by all samples at a position
        # (row / sequence-position components); the gate only sees how the content deviates from the average.
        self.position_slots, self.momentum = int(position_slots), momentum
        if self.position_slots > 0:
            self.register_buffer("pos_mean", torch.zeros(self.position_slots, width))
            self.register_buffer("pos_count", torch.zeros((), dtype=torch.long))  # visual tokens per sample (0: unset)
            self.register_buffer("pos_initialized", torch.zeros((), dtype=torch.bool))
        self.std_h = ChannelStandardizer(width) if standardize else None
        self.std_t = ChannelStandardizer(width) if standardize else None
        self.norm_h = nn.RMSNorm(width)
        self.norm_q = nn.RMSNorm(width)
        self.fc1 = nn.Linear(3 * width, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        # fc2.weight keeps its default random init so that the initial mask depends on the input.
        nn.init.constant_(self.fc2.bias, math.log(init_keep / (1 - init_keep)))

    def center_positions(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, N, W) visual-token hidden of B samples in sequence order -> h − μ (same shape, float32)."""
        h = h.float()
        n = h.shape[1]
        if n > self.position_slots:
            raise ValueError(f"{n} visual tokens per sample > eye_gate.position_slots {self.position_slots}")
        with torch.no_grad():
            if int(self.pos_count) == 0:
                self.pos_count.fill_(n)
            elif int(self.pos_count) != n:
                raise ValueError(f"per-position centring needs a fixed token grid: {n} != {int(self.pos_count)} tokens")
            if self.training:
                batch_mean = h.mean(0)
                if bool(self.pos_initialized):
                    self.pos_mean[:n].lerp_(batch_mean, self.momentum)
                else:
                    self.pos_mean[:n].copy_(batch_mean)
                    self.pos_initialized.fill_(True)
            mean = self.pos_mean[:n] if bool(self.pos_initialized) else h.mean(0)
        return h - mean[None]

    def forward(self, h: torch.Tensor, text: torch.Tensor, target: Optional[torch.Tensor] = None) -> torch.Tensor:
        """h: (N, W) visual-token hidden of one sample, text: (T, W) text-token hidden, target: (2,) scaled target
        point (with target_query) -> logits (N,)."""
        dtype = self.fc1.weight.dtype
        if self.target_embed is not None:
            h = self.std_h(h) if self.std_h is not None else h
            q = self.target_embed(target.to(self.target_embed[0].weight.dtype)).float()
        elif self.std_h is not None:
            h, q = self.std_h(h), self.std_t(text).mean(0)
        else:
            q = text.float().mean(0)
        h = self.norm_h(h.to(dtype))
        q = self.norm_q(q.to(dtype))[None].expand_as(h)
        return self.fc2(F.silu(self.fc1(torch.cat([h, q, h * q], dim=-1)))).squeeze(-1).float()


def budgeted_keep(scores: torch.Tensor, budget: float, contrast: float, iters: int = 40) -> torch.Tensor:
    """Soft keep values of one frame with the budget and the contrast fixed by construction.

    ``m_p = σ(b + α·z_p)`` with ``z`` the scores standardised over the frame's tokens, ``α = contrast`` and ``b``
    found by bisection so that ``mean_p m_p = budget``. The gate only decides which tokens are kept relatively more:
    a uniform mask is impossible (z is standardised) and the spread of m is set by α, so the mask cannot binarise
    and no budget loss is needed.

    Bisection itself is not differentiated. ``b(z)`` is defined implicitly by ``Σ_p σ(b + α z_p) = N·budget``, so
    ``∂b/∂z_q = −α w_q`` with ``w = σ' / Σσ'``; adding ``−α Σ_q w_q (z_q − sg[z_q])`` (value 0) to the bisection
    result gives exactly this gradient.
    """
    z = (scores - scores.mean()) / (scores.std() + 1e-6)
    with torch.no_grad():
        lo = torch.full((), -30.0, device=z.device, dtype=z.dtype)
        hi = torch.full((), 30.0, device=z.device, dtype=z.dtype)
        for _ in range(iters):
            mid = (lo + hi) / 2
            above = torch.sigmoid(mid + contrast * z).mean() > budget
            lo, hi = torch.where(above, lo, mid), torch.where(above, mid, hi)
        bias0 = (lo + hi) / 2
        slope = torch.sigmoid(bias0 + contrast * z)
        slope = slope * (1 - slope)
        w = slope / slope.sum().clamp(min=1e-12)
    bias = bias0 - contrast * (w * (z - z.detach())).sum()
    return torch.sigmoid(bias + contrast * z)


def resize_to_pixel_budget(image: Image.Image, max_pixels: int, factor: int) -> Image.Image:
    """Aspect-preserving downscale so that both sides are multiples of ``factor`` and H*W <= max_pixels."""
    w, h = image.size
    scale = min(1.0, math.sqrt(max_pixels / float(w * h)))
    new_w = max(factor, int(w * scale // factor) * factor)
    new_h = max(factor, int(h * scale // factor) * factor)
    if (new_w, new_h) == (w, h):
        return image
    return image.resize((new_w, new_h), Image.BICUBIC)


@FRAMEWORK_REGISTRY.register("QwenDrivePI")
class Qwen_Drive_PI(baseframework):
    """
    Front-camera driving VLA: Qwen-Drive VLM + DriveMoE-style proprio/trajectory flow-matching expert.

    Sample schema (``examples``: List[dict]):
        - image : List[PIL.Image | np.ndarray]  front camera frames, oldest first, last = current frame
        - lang  : str (optional)                 defaults to ``framework.drive.prompt``
        - state : np.ndarray (state_horizon, state_dim)   normalised ego history
        - action: np.ndarray (T >= action_horizon, action_dim)  normalised future waypoints (training only)
    """

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(QwenDrivePIDefaultConfig, config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        vlm_hf_cfg = self.qwen_vl_interface.model.config
        text_cfg = getattr(vlm_hf_cfg, "text_config", vlm_hf_cfg)
        num_vl_layers = int(text_cfg.num_hidden_layers)
        llm_hidden_size = int(vlm_hf_cfg.hidden_size)
        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers

        diffusion_model_cfg = self.config.framework.action_model.diffusion_model_cfg
        action_dit_hidden_dim = diffusion_model_cfg.get("action_dit_hidden_dim", None) or llm_hidden_size
        self.action_dit_hidden_dim = int(action_dit_hidden_dim)
        populate_layerwise_dit_cfg(
            self.config,
            dit_hidden_dim=self.action_dit_hidden_dim,
            num_dit_layers=num_vl_layers,
        )

        self.action_model: LayerwiseFlowmatchingActionHead = get_action_model(config=self.config)
        self.num_action_dit_layers = len(self.action_model.model.transformer_blocks)
        # The layer-wise head decodes the DiT pre-output (return_pre_output=True); the DiT's own output
        # projection is never used, so keep it out of the optimizer.
        for name in ("proj_out_1", "proj_out_2"):
            module = getattr(self.action_model.model, name, None)
            if module is not None:
                module.requires_grad_(False)

        action_cfg = self.config.framework.action_model
        self.action_horizon = int(action_cfg.action_horizon)
        self.state_horizon = int(action_cfg.get("state_horizon", 1))
        if self.action_model.state_encoder is not None:
            self.action_model.state_encoder = StateTokenEncoder(
                self.action_model.state_encoder, self.state_horizon, self.action_dit_hidden_dim
            )

        # Only every stride-th DiT block cross-attends (2: interleaved with self-attention); the others never read
        # the VLM, so only the cross-attention blocks get a projector (avoids unused parameters under DDP).
        self.interleave_self_attention = bool(diffusion_model_cfg.get("interleave_self_attention", False))
        self.cross_stride = int(diffusion_model_cfg.get("cross_attention_stride", None)
                                or (2 if self.interleave_self_attention else 1))
        self.cross_layer_ids = [i for i in range(self.num_action_dit_layers) if i % self.cross_stride == 0]
        # VLM layer read by each cross-attention block: the deepest layer of its interval [i, i + stride - 1],
        # so that the final VLM layer is used.
        self.vlm_layer_ids = [min(i + self.cross_stride - 1, num_vl_layers - 1) for i in self.cross_layer_ids]
        self.layer_fusion = str(self.config.framework.drive.get("layer_fusion", "none"))
        if self.layer_fusion not in ("none", "interval"):
            raise ValueError(f"drive.layer_fusion must be none / interval, got {self.layer_fusion}")
        if self.layer_fusion == "interval":
            if bool(self.config.framework.drive.get("standardize_vl_hidden", False)):
                raise ValueError("drive.layer_fusion interval is not combined with standardize_vl_hidden")
            # Interval KV-Fusion weights (logits) per cross block over the VLM layers of its interval
            self.layer_fusion_logits = nn.Parameter(torch.zeros(len(self.cross_layer_ids), self.cross_stride))
        self.head_objective = str(self.config.framework.drive.get("head_objective", "flow"))
        if self.head_objective not in ("flow", "regress"):
            raise ValueError(f"drive.head_objective must be flow / regress, got {self.head_objective}")
        self.diagnostics = bool(self.config.framework.drive.get("diagnostics", False))
        self.probe_blocks = []
        if self.diagnostics:
            ids = self.cross_layer_ids
            self.probe_blocks = sorted({ids[0], ids[len(ids) // 2], ids[-1]})
            if not bool(self.config.framework.eye_gate.get("enabled", False)):  # probes: ungated path only
                self.probes = nn.ModuleDict({str(i): PooledProbe(self.action_dit_hidden_dim) for i in self.probe_blocks})
        self.vl_std = None
        if bool(self.config.framework.drive.get("standardize_vl_hidden", False)):
            self.vl_std = nn.ModuleDict({
                kind: nn.ModuleList([ChannelStandardizer(llm_hidden_size) for _ in self.cross_layer_ids])
                for kind in ("visual", "text")
            })
        self.project_layers = nn.ModuleList(
            [
                (
                    nn.Identity()
                    if llm_hidden_size == self.action_dit_hidden_dim
                    else nn.Sequential(
                        nn.LayerNorm(llm_hidden_size),
                        nn.Linear(llm_hidden_size, self.action_dit_hidden_dim),
                    )
                )
                for _ in self.cross_layer_ids
            ]
        )

        gate_cfg = self.config.framework.eye_gate
        self.gate_enabled = bool(gate_cfg.get("enabled", False))
        self.gate_mode = str(gate_cfg.get("mode", "learned"))
        if self.gate_mode not in ("learned", "uniform", "random", "random_scores"):
            raise ValueError(f"eye_gate.mode must be learned / uniform / random / random_scores, got {self.gate_mode}")
        self.num_views = int(self.config.framework.drive.get("num_views", 2))
        if self.gate_enabled and self.gate_mode == "learned":
            self.eye_gate = ViewGate(
                llm_hidden_size, int(gate_cfg.hidden_dim), float(gate_cfg.init_keep),
                standardize=bool(gate_cfg.get("standardize_inputs", True)),
                position_slots=int(gate_cfg.get("position_slots", 2048)) if bool(gate_cfg.get("position_center", False)) else 0,
                target_query=self._gate_query_dim(),
            )

        anchor_cfg = self.config.framework.anchor
        self.anchor_enabled = bool(anchor_cfg.get("enabled", False))
        if self.anchor_enabled:
            self._init_anchor(anchor_cfg, llm_hidden_size)

        dq_cfg = self.config.framework.get("driftq", None) or {}
        self.driftq_enabled = bool(dq_cfg.get("enabled", False))
        if self.driftq_enabled:
            if self.anchor_enabled or (bool(gate_cfg.get("enabled", False)) and str(gate_cfg.get("scheme", "standard"))
                                       not in ("three_path", "standard")):
                raise NotImplementedError("driftq: ungated policy or a DiT-side gate (eye_gate.scheme three_path / standard)")
            if int(action_cfg.num_inference_timesteps) != 1 or self.head_objective != "flow":
                raise ValueError("driftq samples a = ε + v(ε, 0): set action_model.num_inference_timesteps 1 (flow head)")
            state_size = self.state_horizon * int(action_cfg.state_dim)
            action_size = self.action_horizon * int(action_cfg.action_dim)
            make = lambda: DriftCritic(  # noqa: E731
                llm_hidden_size, state_size, action_size, int(dq_cfg.get("critic_hidden", 512)),
                int(dq_cfg.get("critic_layers", 4)), int(dq_cfg.get("critic_queries", 4)),
            )
            self.driftq_critic = nn.ModuleList([make(), make()])
            self.driftq_target = nn.ModuleList([make(), make()])
            self.driftq_target.load_state_dict(self.driftq_critic.state_dict())
            self.driftq_target.requires_grad_(False)
            self.register_buffer("driftq_step", torch.zeros((), dtype=torch.long))  # training forwards (q_warmup_steps)

        ttc_cfg = self.config.framework.get("ttc", None) or {}
        self.ttc_enabled = bool(ttc_cfg.get("enabled", False))
        if self.ttc_enabled:
            hidden = int(ttc_cfg.get("hidden_dim", 256))
            self.ttc_head = nn.Sequential(
                nn.LayerNorm(self.action_dit_hidden_dim), nn.Linear(self.action_dit_hidden_dim, hidden), nn.GELU(),
                nn.Linear(hidden, 4),
            )
            self.ttc_paths = {str(p) for p in ttc_cfg.get("paths", ["A", "B", "C"])}
            if not self.ttc_paths <= {"A", "B", "C"}:
                raise ValueError(f"ttc.paths must be a subset of A / B / C, got {sorted(self.ttc_paths)}")
            gate_scheme = str(gate_cfg.get("scheme", "standard"))
            if self.anchor_enabled or (bool(gate_cfg.get("enabled", False)) and gate_scheme != "three_path"):
                raise NotImplementedError("ttc is implemented for the ungated policy and eye_gate.scheme three_path")

        drive_cfg = self.config.framework.drive
        self.prompt = str(drive_cfg.get("prompt", "predict trajectory"))
        self.current_image_pixels = int(drive_cfg.get("current_image_pixels", 921600))
        self.history_image_pixels = int(drive_cfg.get("history_image_pixels", 174080))
        self.image_factor = int(drive_cfg.get("image_factor", 32))
        self.action_clip = drive_cfg.get("action_clip", None)
        self.vlm_keep = self.gate_enabled and str(gate_cfg.get("scheme", "standard")) == "vlm_keep"
        self.s2_input = self.gate_enabled and str(gate_cfg.get("scheme", "standard")) == "s2_input"
        if self.vlm_keep:
            from starVLA.model.modules.vlm.visual_keep import attach

            attach(self.qwen_vl_interface.model)
        if self.vlm_keep or self.s2_input:
            # training forwards (vlm_keep: removal-threshold ramp; s2_input: temperature annealing)
            self.register_buffer("keep_step", torch.zeros((), dtype=torch.long))
        if self.s2_input and self.gate_mode != "learned":
            raise ValueError("eye_gate.scheme s2_input needs eye_gate.mode learned")
        self.dit_removal = str(gate_cfg.get("dit_removal", "none")) if self.gate_enabled else "none"
        if self.dit_removal not in ("none", "topk"):
            raise ValueError(f"eye_gate.dit_removal must be none / topk, got {self.dit_removal}")
        if str(gate_cfg.get("gate_path", "C")) not in ("C", "B"):
            raise ValueError(f"eye_gate.gate_path must be C / B, got {gate_cfg.gate_path}")
        prune_cfg = drive_cfg.get("token_pruning", None) or {}
        self.prune_method = str(prune_cfg.get("method", "none"))
        from starVLA.model.modules.vlm.token_pruning import METHODS as PRUNE_METHODS

        if self.prune_method not in PRUNE_METHODS:
            raise ValueError(f"drive.token_pruning.method must be one of {PRUNE_METHODS}, got {self.prune_method}")
        self.prune_keep = float(prune_cfg.get("keep_ratio", 1.0))
        hist = prune_cfg.get("history_keep_ratio", None)
        self.prune_history_keep = self.prune_keep if hist is None else float(hist)
        self.prune_alpha = float(prune_cfg.get("alpha", 0.5))
        if self.prune_method != "none" and (self.gate_enabled or self.anchor_enabled):
            raise NotImplementedError("drive.token_pruning is applied to the ungated policy (no eye gate / anchors)")
        self.text_first = bool(drive_cfg.get("text_first", False))
        self.target_flag = bool(drive_cfg.get("target_flag", False))
        self.target_dropout = float(drive_cfg.get("target_dropout", 0.0))
        self.history_flag = bool(drive_cfg.get("history_flag", False))
        self.history_dropout = float(drive_cfg.get("history_dropout", 0.0))
        self.dit_visual_only = bool(drive_cfg.get("dit_visual_only", False))
        if self.gate_enabled:
            if str(gate_cfg.get("gated_loss", "flow")) not in ("flow", "distill"):
                raise ValueError(f"eye_gate.gated_loss must be flow / distill, got {gate_cfg.gated_loss}")
            if str(gate_cfg.get("gated_grad", "all")) not in ("all", "gate_dit", "gate"):
                raise ValueError(f"eye_gate.gated_grad must be all / gate_dit / gate, got {gate_cfg.gated_grad}")

    # ------------------------------------------------------------------
    # Decision anchors
    # ------------------------------------------------------------------
    def _init_anchor(self, anchor_cfg, llm_hidden_size: int) -> None:
        data = np.load(anchor_cfg.path)
        # "waypoints": anchors are trajectories (K, H, 2) in metres (q01/q99 action normalisation).
        # "control": anchors are [accel, curvature] sequences (K, H, 2) (mean/std action normalisation); distances
        # to the ground truth are measured in metres after integrating from each sample's current speed v0.
        self.anchor_space = str(data["space"]) if "space" in data else "waypoints"
        anchors = torch.as_tensor(data["anchors"], dtype=torch.float32)
        if anchors.shape[1] != self.action_horizon:
            raise ValueError(f"anchors have horizon {anchors.shape[1]}, action_horizon is {self.action_horizon}")
        self.register_buffer("anchors", anchors, persistent=False)
        self.register_buffer("residual_std", torch.as_tensor(data["residual_std"], dtype=torch.float32), persistent=False)
        if self.anchor_space == "control":
            self.anchor_dt = float(data["dt"])
            self.register_buffer("action_mean", torch.as_tensor(data["action_mean"], dtype=torch.float32), persistent=False)
            self.register_buffer("action_std", torch.as_tensor(data["action_std"], dtype=torch.float32), persistent=False)
        else:
            self.register_buffer("action_q01", torch.as_tensor(data["action_q01"], dtype=torch.float32), persistent=False)
            self.register_buffer("action_q99", torch.as_tensor(data["action_q99"], dtype=torch.float32), persistent=False)
        self.anchor_stage = int(anchor_cfg.stage)
        if anchor_cfg.reference not in ("soft", "hard"):
            raise ValueError(f"anchor.reference must be soft / hard, got {anchor_cfg.reference}")

        tokenizer = self.qwen_vl_interface.processor.tokenizer
        self.anchor_query_text = str(anchor_cfg.query_token)
        self.anchor_query_id = int(tokenizer.convert_tokens_to_ids(self.anchor_query_text))
        embed = self.qwen_vl_interface.model.model.language_model.embed_tokens
        self.anchor_query = nn.Parameter(embed.weight[self.anchor_query_id].detach().clone().float())
        embed.register_forward_hook(self._replace_query_embedding)

        hidden = int(anchor_cfg.classifier_hidden)
        self.anchor_classifier = nn.Sequential(
            nn.LayerNorm(llm_hidden_size), nn.Linear(llm_hidden_size, hidden), nn.GELU(), nn.Linear(hidden, len(anchors))
        )
        # per-step embedding of the (normalised) reference trajectory -> query bias of the action tokens
        self.anchor_embed = nn.Sequential(
            nn.Linear(2, self.action_dit_hidden_dim), nn.SiLU(), nn.Linear(self.action_dit_hidden_dim, self.action_dit_hidden_dim)
        )

    def _replace_query_embedding(self, module, inputs, output):
        """Forward hook on the token embedding: the query token gets the learned query vector."""
        is_query = inputs[0] == self.anchor_query_id
        if not is_query.any():
            return output
        output = output.clone()
        output[is_query] = self.anchor_query.to(output.dtype)
        return output

    def _normalize_actions(self, a: torch.Tensor) -> torch.Tensor:
        if self.anchor_space == "control":
            return (a - self.action_mean) / self.action_std.clamp(min=1e-6)
        return 2.0 * (a - self.action_q01) / (self.action_q99 - self.action_q01).clamp(min=1e-6) - 1.0

    def _unnormalize_actions(self, x: torch.Tensor) -> torch.Tensor:
        if self.anchor_space == "control":
            return x * self.action_std + self.action_mean
        return (x + 1.0) / 2.0 * (self.action_q99 - self.action_q01) + self.action_q01

    def _to_metres(self, a: torch.Tensor, v0: Optional[torch.Tensor]) -> torch.Tensor:
        """Raw actions (B, [K,] H, 2) -> positions in metres (controls are integrated from v0 (B,))."""
        if self.anchor_space != "control":
            return a
        v0 = v0.to(a.device, a.dtype)
        if a.dim() == 4:
            v0 = v0[:, None].expand(-1, a.shape[1])
        return unicycle_rollout(a, v0, self.anchor_dt)

    def _gate_query_dim(self) -> int:
        """Size of the gate's query vector (0: mean of the text-token hidden)."""
        query = str(self.config.framework.eye_gate.get("query", "text"))
        if query == "target_state":
            return 2 + int(self.config.framework.action_model.state_horizon) * self._gate_state_dim()
        return {"text": 0, "target": 2, "target_speed": 3}[query]

    def _gate_state_dim(self) -> int:
        """Per-step ego-state channels in the target_state gate query: the DiT state without its target-point
        columns (the target enters the query once, as [x, y] / target_scale, so that it can be mirrored)."""
        data_cfg = self.config.get("datasets", {}).get("vla_data", {})
        with_target = str(data_cfg.get("state_mode", "drivemoe")) == "traj" and bool(data_cfg.get("state_target_point", True))
        drive = self.config.framework.drive
        flags = int(bool(drive.get("target_flag", False))) + int(bool(drive.get("history_flag", False)))
        return int(self.config.framework.action_model.state_dim) - (2 if with_target else 0) - flags

    def _flag_state(self, state: torch.Tensor, present: torch.Tensor, history: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(N, T, 7) traj data state -> (N, T, 8) or (N, T, 9): target columns (the last two) zeroed where ``present``
        (N,) is 0, the target flag appended; with history_flag, the past steps' x, y, heading_rel, speed and every
        step's acc_lon zeroed where ``history`` (N,) is 0 (default: given), the history flag appended."""
        present = present.to(state.dtype)[:, None, None]
        state = torch.cat([state[..., :-2], state[..., -2:] * present], dim=-1)
        out = [state, present.expand(-1, state.shape[1], 1)]
        if self.history_flag:
            h = torch.ones(state.shape[0], device=state.device) if history is None else history
            h = h.to(state.dtype)[:, None, None]
            keep = torch.ones_like(state)
            keep[:, :-1, 0:4] = 0  # past x, y, heading_rel, speed
            keep[:, :, 4] = 0  # acc_lon
            out[0] = state * (h + (1 - h) * keep)
            out.append(h.expand(-1, state.shape[1], 1))
        return torch.cat(out, dim=-1)

    def _gate_target(self, examples: List[dict], device) -> Optional[torch.Tensor]:
        """(B, D) gate query vector: navigation target point / target_scale (eye_gate.query = target), + v0 /
        speed_scale (target_speed), or + the flattened normalised ego state without its target columns (target_state)."""
        gate_cfg = self.config.framework.eye_gate
        if not (self.gate_enabled and str(gate_cfg.get("query", "text")) in ("target", "target_speed", "target_state")):
            return None
        if "target_xy" in examples[0]:
            xy = [ex["target_xy"] for ex in examples]
        else:
            xy = [ex["meta"]["target_xy"] for ex in examples]
        xy = torch.as_tensor(np.asarray(xy, dtype=np.float32), device=device) / float(gate_cfg.get("target_scale", 25.0))
        if str(gate_cfg.get("query", "text")) == "target_speed":
            v0 = self._current_speed(examples, device)[:, None] / float(gate_cfg.get("speed_scale", 20.0))
            xy = torch.cat([xy, v0], dim=1)
        elif str(gate_cfg.get("query", "text")) == "target_state":
            n = self._gate_state_dim()
            state = np.stack([np.asarray(ex["state"], dtype=np.float32)[..., :n].reshape(-1) for ex in examples])
            xy = torch.cat([xy, torch.as_tensor(state, device=device)], dim=1)
        return xy

    @staticmethod
    def _current_speed(examples: List[dict], device) -> Optional[torch.Tensor]:
        """Current speed v0 (B,) in m/s (``v0``, or ``meta["v0"]``), needed by control-space anchors."""
        if "v0" in examples[0]:
            speeds = [ex["v0"] for ex in examples]
        elif "v0" in examples[0].get("meta", {}):
            speeds = [ex["meta"]["v0"] for ex in examples]
        else:
            return None
        return torch.as_tensor(np.asarray(speeds, dtype=np.float32), device=device)

    def _anchor_reference(self, logits: torch.Tensor):
        """Reference trajectory (B, H, 2) in metres, top-N anchor ids and weights."""
        cfg = self.config.framework.anchor
        if cfg.reference == "hard":
            ids = logits.argmax(-1, keepdim=True)
            weights = torch.ones_like(ids, dtype=torch.float32)
            return self.anchors[ids[:, 0]], ids, weights
        top_logits, ids = logits.topk(int(cfg.reference_top_n), dim=-1)
        weights = torch.softmax(top_logits.float() / float(cfg.reference_temperature), dim=-1)
        return (weights[..., None, None] * self.anchors[ids]).sum(1), ids, weights

    def _anchor_distances(self, gt: torch.Tensor, v0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """AnchorVLA Eq. 3: mean point-wise L2 distance in metres (B, K) between the ground truth and every anchor
        (control anchors are integrated from each sample's v0, like the ground-truth controls)."""
        anchors = self.anchors[None].expand(gt.shape[0], -1, -1, -1)
        return torch.linalg.norm(self._to_metres(gt, v0)[:, None] - self._to_metres(anchors, v0), dim=-1).mean(-1)

    def _anchor_losses(self, logits: torch.Tensor, gt_m: torch.Tensor, v0: Optional[torch.Tensor] = None) -> dict:
        cfg = self.config.framework.anchor
        dist = self._anchor_distances(gt_m, v0)
        near_d, near_ids = (-dist).topk(int(cfg.target_top_n), dim=-1)
        target = torch.zeros_like(dist).scatter_(1, near_ids, torch.softmax(near_d / float(cfg.target_gamma), dim=-1))
        log_p = torch.log_softmax(logits.float(), dim=-1)
        nearest = dist.argmin(-1)
        top_ref = logits.topk(int(cfg.reference_top_n), dim=-1).indices
        return {
            "loss_anchor_cls": -(target * log_p).sum(-1).mean(),
            "anchor_top1_acc": (logits.argmax(-1) == nearest).float().mean().detach(),
            "anchor_topn_recall": (top_ref == nearest[:, None]).any(-1).float().mean().detach(),
        }

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    def _prepare_images(self, frames: List) -> List[Image.Image]:
        frames = to_pil_preserve(list(frames))
        out = []
        for i, img in enumerate(frames):
            budget = self.current_image_pixels if i == len(frames) - 1 else self.history_image_pixels
            out.append(resize_to_pixel_budget(img.convert("RGB"), budget, self.image_factor))
        return out

    def _prepare_inputs(self, examples: List[dict]):
        batch_images = [self._prepare_images(example["image"]) for example in examples]
        instructions = [example.get("lang") or self.prompt for example in examples]
        if self.anchor_enabled:
            instructions = [f"{text}{self.anchor_query_text}" for text in instructions]
        state = None
        if self.action_model.state_encoder is not None and "state" in examples[0]:
            state = np.stack([np.asarray(example["state"], dtype=np.float32) for example in examples])
            state = state.reshape(len(examples), -1, state.shape[-1])  # (B, T_state, state_dim)
        return batch_images, instructions, state

    def _head_dtype(self) -> torch.dtype:
        return next(self.action_model.parameters()).dtype

    def _project_hidden(self, all_hidden, visual: Optional[torch.Tensor] = None,
                        valid: Optional[torch.Tensor] = None) -> list:
        """VLM hidden states (all layers) -> one projected entry per DiT block (self-attention blocks alias the
        preceding cross-attention entry). visual / valid (B, L) bool: image tokens / non-padding tokens, needed with
        drive.standardize_vl_hidden."""
        hidden_states = all_hidden[-self.num_action_dit_layers :]
        proj_dtype = next(self.project_layers.parameters(), torch.empty(0, dtype=self._head_dtype())).dtype
        projected = {}
        for k, (i, j, proj) in enumerate(zip(self.cross_layer_ids, self.vlm_layer_ids, self.project_layers)):
            if self.layer_fusion == "interval":  # Interval KV-Fusion: weighted sum of the interval's projected layers
                layers = list(range(j - self.cross_stride + 1, j + 1))
                w = self.layer_fusion_logits[k].float().softmax(0)
                projected[i] = sum(w[n] * proj(hidden_states[l].to(proj_dtype)).float() for n, l in enumerate(layers))
                projected[i] = projected[i].to(proj_dtype)
                continue
            h = hidden_states[j]
            if self.vl_std is not None:
                if visual is None or valid is None:
                    raise ValueError("drive.standardize_vl_hidden needs the image-token and padding masks")
                z = torch.zeros(h.shape, dtype=torch.float32, device=h.device)  # padding stays 0
                for kind, sel in (("visual", valid & visual), ("text", valid & ~visual)):
                    if sel.any():
                        z[sel] = self.vl_std[kind][k](h[sel])
                h = z
            projected[i] = proj(h.to(proj_dtype))
        vl_embs_list = []
        for i in range(self.num_action_dit_layers):
            vl_embs_list.append(projected[i] if i in projected else vl_embs_list[-1])
        return vl_embs_list

    def _embed_inputs(self, batch_images: List, instructions: List[str]) -> dict:
        """The LLM's input without running it: token embeddings with the image tokens' vision-encoder (+ merger)
        output scattered in, M-RoPE position ids (3, B, L), attention mask, frame index per token (-1: text)."""
        qi = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        vm = self.qwen_vl_interface.model.model
        input_ids = qi["input_ids"]
        emb = vm.get_input_embeddings()(input_ids)
        image = vm.get_image_features(qi["pixel_values"], qi["image_grid_thw"], return_dict=True).pooler_output
        image = torch.cat(image, dim=0).to(emb.device, emb.dtype)
        image_mask, _ = vm.get_placeholder_mask(input_ids, inputs_embeds=emb, image_features=image)
        emb = emb.masked_scatter(image_mask, image)
        attn = qi.get("attention_mask")
        attn = torch.ones(input_ids.shape, dtype=torch.long, device=emb.device) if attn is None else attn
        position_ids = vm.compute_3d_position_ids(
            input_ids=input_ids, inputs_embeds=emb, image_grid_thw=qi["image_grid_thw"], attention_mask=attn,
            mm_token_type_ids=qi.get("mm_token_type_ids"),
        )
        return {"qi": qi, "emb": emb, "position_ids": position_ids, "attn": attn, "view_ids": self._visual_view_ids(qi)}

    def _language_hidden(self, emb, position_ids, attn, **kwargs):
        """All hidden states of the language model run on given input embeddings."""
        return self.qwen_vl_interface.model.model.language_model(
            inputs_embeds=emb, position_ids=position_ids, attention_mask=attn, use_cache=False,
            output_hidden_states=True, return_dict=True, **kwargs,
        ).hidden_states

    def _encode_pruned(self, batch_images: List, instructions: List[str]) -> tuple:
        """drive.token_pruning: _encode_vl_hidden_states with image tokens removed before the LLM. The kept tokens keep
        their M-RoPE positions. gate_inputs additionally carries the unpruned layout ("full_view_ids", "kept") so
        that the selection can be drawn on the token grid."""
        from starVLA.model.modules.vlm.token_pruning import gather_tokens, left_pack, select_visual

        e = self._embed_inputs(batch_images, instructions)
        view_ids, attn = e["view_ids"], e["attn"].bool()
        visual = view_ids >= 0
        keep = attn.clone()
        for b in range(keep.shape[0]):
            sel = select_visual(e["emb"][b][visual[b]], view_ids[b][visual[b]], self.prune_method, self.prune_keep,
                                self.prune_history_keep, self.prune_alpha)
            keep[b, visual[b]] = sel & attn[b, visual[b]]
        index, valid = left_pack(keep)
        emb = gather_tokens(e["emb"], index) * valid[..., None].to(e["emb"].dtype)
        position_ids = gather_tokens(e["position_ids"], index, seq_dim=2)
        view_p = torch.where(valid, torch.gather(view_ids, 1, index), torch.full_like(index, -1))
        hidden = self._language_hidden(emb, position_ids, valid.long())
        vis_p = view_p >= 0
        vl_embs_list = self._project_hidden(hidden, vis_p, valid)
        gate_inputs = {
            "final_hidden": hidden[-1], "view_ids": view_p, "image_grid_thw": e["qi"]["image_grid_thw"],
            "text_mask": (~vis_p) & valid, "full_view_ids": view_ids, "kept": keep,
        }
        if self.dit_visual_only:
            valid = valid & vis_p
        return vl_embs_list, valid, gate_inputs

    def _vlm_keep_prepare(self, batch_images: List, instructions: List[str], examples: List[dict]) -> dict:
        """scheme vlm_keep: one vision-encoder pass, the gate on the pre-LLM image embeddings, and a function that runs
        the language model with given per-token keep weights."""
        e = self._embed_inputs(batch_images, instructions)
        qi, emb, position_ids, attn, view_ids = e["qi"], e["emb"], e["position_ids"], e["attn"], e["view_ids"]
        vm = self.qwen_vl_interface.model.model
        visual = view_ids >= 0
        gate_inputs = {
            "final_hidden": emb,  # the gate reads the image-token embeddings before the language model
            "view_ids": view_ids,
            "image_grid_thw": qi["image_grid_thw"],
            "text_mask": (~visual) & attn.bool(),
        }
        target = self._gate_target(examples, emb.device)
        if target is not None:
            gate_inputs["target"] = target

        def run(keep):
            out = vm.language_model(
                inputs_embeds=emb, position_ids=position_ids, attention_mask=attn, use_cache=False,
                output_hidden_states=True, return_dict=True, visual_keep=keep,
            )
            return self._project_hidden(out.hidden_states, visual, attn.bool())

        return {"run": run, "gate_inputs": gate_inputs, "attention_mask": attn.bool(), "visual": visual}

    def _removal_tau(self) -> float:
        gate_cfg = self.config.framework.eye_gate
        tau = float(gate_cfg.get("removal_threshold", 0.1))
        warm = int(gate_cfg.get("removal_warmup_steps", 0))
        if self.training and warm > 0:
            return tau * min(1.0, float(self.keep_step) / warm)
        return tau

    def _encode_vl_hidden_states(self, batch_images: List, instructions: List[str]) -> tuple:
        """Run the VLM, keep the last ``num_action_dit_layers`` hidden states and project them to the expert width.

        The returned list has one entry per DiT block; entries for self-attention blocks are placeholders
        (the DiT ignores them) that alias the preceding cross-attention entry.
        """
        # Without gradient while the trainer keeps the backbone frozen (LP-FT, trainer.backbone_freeze_epochs).
        frozen = self.training and bool(getattr(self, "backbone_frozen", False))
        if self.prune_method != "none":
            if self.text_first:
                raise NotImplementedError("drive.token_pruning is not combined with text_first")
            with torch.no_grad() if frozen else nullcontext():
                return self._encode_pruned(batch_images, instructions)
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, instructions=instructions, text_first=self.text_first
        )
        attention_mask = qwen_inputs.get("attention_mask", None)
        # Call the inner Qwen3.5 model (no LM head): only hidden states are needed.
        with torch.no_grad() if frozen else nullcontext():
            qwenvl_outputs = self.qwen_vl_interface.model.model(
                **qwen_inputs,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
        all_hidden = qwenvl_outputs.hidden_states
        if attention_mask is not None:
            attention_mask = attention_mask.to(dtype=torch.bool)
        else:
            attention_mask = torch.ones(qwen_inputs["input_ids"].shape, dtype=torch.bool, device=all_hidden[-1].device)
        view_ids = self._visual_view_ids(qwen_inputs)
        visual = view_ids >= 0
        vl_embs_list = self._project_hidden(all_hidden, visual, attention_mask)
        text_mask = (~visual) & attention_mask
        if self.text_first:
            # q: the prompt only. Template tokens after the images have seen the images.
            pos = torch.arange(visual.shape[1], device=visual.device)[None]
            first_visual = torch.where(visual, pos, visual.shape[1]).min(1, keepdim=True).values
            text_mask = text_mask & (pos < first_visual)
        gate_inputs = {
            "final_hidden": all_hidden[-1],
            "view_ids": view_ids,
            "image_grid_thw": qwen_inputs.get("image_grid_thw"),
            "text_mask": text_mask,
        }
        if self.dit_visual_only:
            attention_mask = attention_mask & visual  # the expert's cross-attention sees the visual tokens only
        if self.anchor_enabled:
            is_query = qwen_inputs["input_ids"] == self.anchor_query_id
            if not bool((is_query.sum(1) == 1).all()):
                raise RuntimeError("expected exactly one anchor query token per sample")
            gate_inputs["query_hidden"] = all_hidden[-1][is_query]  # (B, W)
        return vl_embs_list, attention_mask, gate_inputs

    # ------------------------------------------------------------------
    # Visual evidence gate
    # ------------------------------------------------------------------
    def _visual_view_ids(self, qwen_inputs) -> torch.Tensor:
        """(B, L) long: index of the frame each visual token belongs to, -1 for non-visual tokens."""
        input_ids = qwen_inputs["input_ids"]
        is_visual = input_ids == self.qwen_vl_interface.model.config.image_token_id
        merge = int(self.qwen_vl_interface.processor.image_processor.merge_size)
        per_image = (qwen_inputs["image_grid_thw"].prod(-1) // merge**2).view(input_ids.shape[0], -1)  # (B, V)
        order = torch.cumsum(is_visual.long(), dim=1) - 1  # rank of each visual token within its sample
        bounds = torch.cumsum(per_image, dim=1)  # (B, V) exclusive upper bounds per frame
        view = torch.searchsorted(bounds, order.clamp(min=0), right=True)
        return torch.where(is_visual, view, torch.full_like(view, -1))

    def _gate_keep(self, gate_inputs: dict, attention_mask: torch.Tensor, return_logits: bool = False,
                   temperature: Optional[float] = None):
        """Keep values m (B, L) in [0, 1] for visual tokens, 1 elsewhere.

        With ``return_logits`` (learned mode) also returns the pre-sigmoid gate logits ℓ of the visual tokens
        (concatenated over the batch). ``temperature`` overrides eye_gate.temperature (sigmoid parameterisation)."""
        view_ids = gate_inputs["view_ids"]
        keep = torch.ones(view_ids.shape, dtype=torch.float32, device=view_ids.device)
        visual = view_ids >= 0
        budget = float(self.config.framework.eye_gate.budget)
        if self.gate_mode == "uniform":
            keep = torch.where(visual, torch.full_like(keep, budget), keep)
            return (keep, None) if return_logits else keep
        if self.gate_mode == "random":
            keep = torch.where(visual, torch.bernoulli(torch.full_like(keep, budget)), keep)
            return (keep, None) if return_logits else keep
        if self.gate_mode == "random_scores":
            contrast = float(self.config.framework.eye_gate.get("contrast", 2.0))
            for b in range(keep.shape[0]):
                frames = view_ids[b][visual[b]]
                m = torch.empty(frames.shape, dtype=keep.dtype, device=keep.device)
                for v in frames.unique():
                    sel = frames == v
                    m[sel] = budgeted_keep(torch.randn(int(sel.sum()), device=keep.device), budget, contrast)
                keep[b, visual[b]] = m
            return (keep, None) if return_logits else keep

        hidden = gate_inputs["final_hidden"]
        text = gate_inputs["text_mask"] if "text_mask" in gate_inputs else (~visual) & attention_mask
        gate_cfg = self.config.framework.eye_gate
        tau = float(gate_cfg.get("temperature", 1.0)) if temperature is None else float(temperature)
        budgeted = str(gate_cfg.get("parameterization", "sigmoid")) == "budgeted"
        rows, logits = [], []
        vis_hidden = [hidden[b][visual[b]] for b in range(hidden.shape[0])]
        if self.eye_gate.position_slots > 0:
            if len({v.shape[0] for v in vis_hidden}) != 1:
                raise ValueError("per-position centring needs the same number of visual tokens in every sample")
            vis_hidden = list(self.eye_gate.center_positions(torch.stack(vis_hidden)))
        for b in range(hidden.shape[0]):
            row = keep[b].clone()
            target = gate_inputs["target"][b] if "target" in gate_inputs else None
            logit = self.eye_gate(vis_hidden[b], hidden[b][text[b]], target)
            if budgeted:
                frames = view_ids[b][visual[b]]
                m = torch.empty_like(logit)
                for v in frames.unique():
                    sel = frames == v
                    m[sel] = budgeted_keep(logit[sel], budget, float(gate_cfg.get("contrast", 2.0)))
                row[visual[b]] = m
            else:
                row[visual[b]] = torch.sigmoid(logit / tau)
            rows.append(row)
            logits.append(logit)
        keep = torch.stack(rows)
        return (keep, torch.cat(logits)) if return_logits else keep

    @staticmethod
    def _cross_attention_bias(attention_mask: torch.Tensor, keep: Optional[torch.Tensor], dtype) -> torch.Tensor:
        """Additive cross-attention bias: log m on visual tokens (0 when keep is None), -inf on padding."""
        bias = torch.zeros(attention_mask.shape, dtype=torch.float32, device=attention_mask.device)
        if keep is not None:
            bias = torch.log(keep.clamp(min=0.0))  # log 0 = -inf for fully dropped tokens (random mode)
        bias = bias.masked_fill(~attention_mask, float("-inf"))
        return bias.to(dtype)

    def _topk_keep(self, keep: torch.Tensor, view_ids: torch.Tensor, soft: bool = True) -> torch.Tensor:
        """eye_gate.dit_removal topk: per frame the ceil(removal_keep * N) visual tokens with the largest m keep m (soft)
        or 1 (``soft=False``); the others get 0 (removed from the DiT's cross-attention). Non-visual tokens: 1."""
        gate_cfg = self.config.framework.eye_gate
        frac = gate_cfg.get("removal_keep", None)
        frac = float(gate_cfg.budget) if frac is None else float(frac)
        out = torch.ones_like(keep)
        visual = view_ids >= 0
        for b in range(keep.shape[0]):
            for v in view_ids[b][visual[b]].unique():
                idx = (view_ids[b] == v).nonzero().squeeze(1)
                k = min(len(idx), max(1, math.ceil(frac * len(idx))))
                top = keep[b, idx].detach().topk(k).indices
                kept = torch.zeros(len(idx), dtype=torch.bool, device=keep.device)
                kept[top] = True
                out[b, idx] = torch.where(kept, keep[b, idx] if soft else torch.ones_like(keep[b, idx]),
                                          torch.zeros_like(keep[b, idx]))
        return out

    def _keep_stats(self, keep: torch.Tensor, view_ids: torch.Tensor) -> torch.Tensor:
        """(B, V) mean keep per frame."""
        means = []
        for v in range(self.num_views):
            idx = (view_ids == v).float()
            means.append((keep * idx).sum(1) / idx.sum(1).clamp(min=1.0))
        return torch.stack(means, dim=1)

    def _mask_mutual_information(self, keep: torch.Tensor, view_ids: torch.Tensor) -> tuple:
        """Σ_v I_v with I_v = mean_p [H(m̄_p) − mean_x H(m_p(x))] over the global batch.

        Every frame of a view has the same token grid (fixed camera resolution), so token p is the same image
        location in every sample. Returns (I, marginal entropy, conditional entropy), each summed over views.
        """
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        world = torch.distributed.get_world_size() if distributed else 1

        def entropy(p):
            p = p.clamp(1e-6, 1 - 1e-6)
            return -(p * p.log() + (1 - p) * (1 - p).log())

        mi, h_marg, h_cond = 0.0, 0.0, 0.0
        for v in range(self.num_views):
            m = torch.stack([keep[b][view_ids[b] == v] for b in range(keep.shape[0])])  # (B, P)
            local_sum = m.sum(0)
            total = local_sum.detach().clone()
            n = torch.tensor([float(m.shape[0])], device=m.device)
            if distributed:
                sizes = torch.tensor([m.shape[1], -m.shape[1]], device=m.device)
                torch.distributed.all_reduce(sizes, op=torch.distributed.ReduceOp.MAX)
                if int(sizes[0]) != -int(sizes[1]):
                    raise ValueError(f"view {v}: token grids differ across ranks; the mask MI needs a fixed grid")
                torch.distributed.all_reduce(total)
                torch.distributed.all_reduce(n)
            # Value: the global mean. Gradient: scaled by the world size, because the gradient reduction averages
            # over ranks while the samples of every rank enter the marginal.
            marginal = (total + world * (local_sum - local_sum.detach())) / n
            hm = entropy(marginal).mean()
            hc = entropy(m).mean()
            mi, h_marg, h_cond = mi + hm - hc, h_marg + hm.detach(), h_cond + hc.detach()
        return mi, h_marg, h_cond

    # ------------------------------------------------------------------
    # Training / inference
    # ------------------------------------------------------------------
    def forward(self, examples: List[dict] = None, predict: bool = False, **kwargs) -> dict:
        """Training loss, or (``predict=True``) sampled actions.

        Prediction is routed through ``forward`` so that parameter-sharding wrappers (FSDP2) that hook the
        root ``forward`` gather the parameters for inference as well.
        """
        if predict:
            with torch.no_grad():
                return self._predict(examples)
        if self.driftq_enabled:
            return self._driftq_losses(examples)
        batch_images, instructions, state = self._prepare_inputs(examples)
        if self.vlm_keep:
            return self._vlm_keep_losses(examples, batch_images, instructions, state)
        if self.s2_input:
            return self._s2_input_losses(examples, batch_images, instructions, state)
        vl_embs_list, attention_mask, gate_inputs = self._encode_vl_hidden_states(batch_images, instructions)

        device, dtype = vl_embs_list[-1].device, self._head_dtype()
        gate_target = self._gate_target(examples, device)
        if gate_target is not None:
            gate_inputs["target"] = gate_target
        vl_embs_list = [h.to(dtype) for h in vl_embs_list]
        actions = torch.as_tensor(np.array([example["action"] for example in examples]), device=device, dtype=dtype)
        actions_target = actions[:, -self.action_horizon :, :]

        out, total = {}, 0.0
        flow_target, query_bias, flow_weight, loss_type = actions_target, None, 1.0, "mse"
        if self.anchor_enabled:
            anchor_cfg = self.config.framework.anchor
            logits = self.anchor_classifier(gate_inputs["query_hidden"].to(self.anchor_classifier[0].weight.dtype))
            gt_m = self._unnormalize_actions(actions_target.float())
            v0 = self._current_speed(examples, device)
            anchor_out = self._anchor_losses(logits, gt_m, v0)
            total = total + float(anchor_cfg.cls_loss_weight) * anchor_out["loss_anchor_cls"]
            out.update({k: v.detach() for k, v in anchor_out.items()})
            if self.anchor_stage == 1:
                out["action_loss"] = total
                return out
            reference, _, weights = self._anchor_reference(logits)
            out["anchor_weight_top1"] = weights[:, 0].mean().detach()
            out["anchor_weight_entropy"] = -(weights * weights.clamp(min=1e-12).log()).sum(-1).mean().detach()
            flow_target = ((gt_m - reference) / self.residual_std).to(dtype)
            query_bias = self.anchor_embed(self._normalize_actions(reference).to(self.anchor_embed[0].weight.dtype))
            flow_weight, loss_type = float(anchor_cfg.flow_loss_weight), str(anchor_cfg.flow_loss)

        repeat = self.config.trainer.get("repeated_diffusion_steps", None) if self.config.get("trainer") else None
        repeat = int(repeat or self.config.framework.action_model.get("repeated_diffusion_steps", 1))

        flow_target = flow_target.repeat(repeat, 1, 1)
        query_bias = query_bias.repeat(repeat, 1, 1) if query_bias is not None else None
        vl_embs_list = [h.repeat(repeat, 1, 1) for h in vl_embs_list]
        state_t, states = self._training_states(examples, state, repeat, out, device, dtype)

        if not self.gate_enabled:
            if self.head_objective == "regress":  # x = 0 at t = 0: the velocity target is the action itself
                noise = torch.zeros_like(flow_target)
                t = torch.zeros(flow_target.shape[0], device=device, dtype=dtype)
            else:
                noise = torch.randn(flow_target.shape, device=device, dtype=dtype)
                t = self.action_model.sample_time(flow_target.shape[0], device=device, dtype=dtype)
            flow, v_pred, *hidden = self.action_model(
                vl_embs_list, flow_target, state_t, encoder_attention_mask=attention_mask.repeat(repeat, 1),
                query_bias=query_bias, loss_type=loss_type, noise=noise, t=t, return_velocity=True,
                return_hidden=self.ttc_enabled,
            )
            if self.anchor_enabled:
                out["loss_flow"] = flow.detach()
            out["action_loss"] = total + flow_weight * flow
            if self.ttc_enabled:
                loss_ttc, logs = self._ttc_loss(hidden[0], self._lead_targets(examples, device))
                out["action_loss"] = out["action_loss"] + loss_ttc
                out.update(logs)
            if self.diagnostics:
                out["loss_head"] = flow.detach()  # action_loss below also carries the probes' losses
                err = ((v_pred.float() - (flow_target - noise).float()) ** 2).mean(dim=(0, 1))  # per action dim
                for k in range(err.shape[0]):
                    out[f"loss_dim{k}"] = err[k].detach()
                n = len(examples)
                visual = (gate_inputs["view_ids"] >= 0) & attention_mask
                targets = self._probe_targets(examples, device)
                probe_total = 0.0
                for i in self.probe_blocks:
                    pred = self.probes[str(i)](vl_embs_list[i][:n].detach(), visual)
                    lp = ((pred - targets) ** 2).mean()
                    out[f"probe_loss_block{i}"] = lp.detach()
                    probe_total = probe_total + lp
                out["action_loss"] = out["action_loss"] + probe_total  # probes only (inputs detached)
            return out

        # Gated and ungated paths share the VLM forward and the flow-matching sample (noise, t).
        gate_cfg = self.config.framework.eye_gate
        if self.gate_mode in ("learned", "random_scores") and str(gate_cfg.get("scheme", "standard")) == "three_path":
            if states is None:
                raise ValueError("eye_gate.scheme three_path needs drive.target_flag and a target point in the state")
            return self._three_path_losses(out, total, gate_inputs, attention_mask, vl_embs_list, flow_target, states,
                                           repeat, device, dtype, examples=examples)
        if self.gate_mode == "learned" and str(gate_cfg.get("scheme", "standard")) == "textdrop":
            return self._textdrop_losses(out, total, gate_inputs, attention_mask, vl_embs_list, flow_target, state_t,
                                         query_bias, flow_weight, loss_type, repeat, device, dtype)
        distill = self.gate_mode == "learned" and str(gate_cfg.get("gated_loss", "flow")) == "distill"
        gated_grad = str(gate_cfg.get("gated_grad", "all")) if self.gate_mode == "learned" else "all"
        # Separated gradients: the gated path sees the VLM features and the gate input detached.
        gated_embs, gate_in = vl_embs_list, gate_inputs
        if gated_grad != "all":
            gated_embs = [h.detach() for h in vl_embs_list]
            gate_in = dict(gate_inputs, final_hidden=gate_inputs["final_hidden"].detach())
        keep, gate_logits = self._gate_keep(gate_in, attention_mask, return_logits=True)
        noise = torch.randn(flow_target.shape, device=device, dtype=dtype)
        t = self.action_model.sample_time(flow_target.shape[0], device=device, dtype=dtype)

        def flow_loss(keep_or_none, embs):
            bias = self._cross_attention_bias(attention_mask, keep_or_none, dtype).repeat(repeat, 1)
            return self.action_model(
                embs, flow_target, state_t, encoder_attention_mask=bias, noise=noise, t=t,
                query_bias=query_bias, loss_type=loss_type, return_velocity=True,
            )

        full_w = float(gate_cfg.full_loss_weight) if self.gate_mode == "learned" else 0.0
        if full_w > 0 or distill:
            loss_full, v_full = flow_loss(None, vl_embs_list)
            out["loss_full"] = loss_full.detach()
            if full_w > 0:
                total = total + flow_weight * full_w * loss_full
        loss_gated, v_gated = flow_loss(keep, gated_embs)
        out["loss_gated"] = loss_gated.detach()
        if distill:
            loss_gate = ((v_gated.float() - v_full.detach().float()) ** 2).mean()
            out["loss_distill"] = loss_gate.detach()
            if bool(gate_cfg.get("eval_controls", False)):
                # same distillation loss with the keep values moved to random positions: > loss_distill when the
                # learned placement matters (no gradient)
                with torch.no_grad():
                    rand = self._shuffled_keep(keep.detach(), gate_inputs["view_ids"])
                    _, v_rand = flow_loss(rand, [h.detach() for h in gated_embs])
                    out["loss_distill_random"] = ((v_rand.float() - v_full.float()) ** 2).mean()
        else:
            loss_gate = loss_gated
        if gated_grad == "gate":
            out["gate_loss"] = flow_weight * loss_gate  # backpropagated separately; the trainer drops its DiT grads
        else:
            total = total + flow_weight * loss_gate
        keep_mean = self._keep_stats(keep, gate_inputs["view_ids"])  # (B, V)
        for v in range(self.num_views):
            out[f"keep_view{v}"] = keep_mean[:, v].mean().detach()
        cur = gate_inputs["view_ids"] == self.num_views - 1
        if keep.shape[0] > 1 and bool((cur.sum(1) == cur.sum(1)[0]).all()):
            # input dependence of the current-frame mask: std over the batch per token, mean over tokens
            m_cur = torch.stack([keep[b][cur[b]] for b in range(keep.shape[0])])
            out["keep_xsample_std"] = m_cur.std(0).mean().detach()
        if self.gate_mode == "learned":
            if float(gate_cfg.budget_loss_weight) > 0:
                loss_budget = ((keep_mean - float(gate_cfg.budget)) ** 2).sum(1).mean()
                total = total + float(gate_cfg.budget_loss_weight) * loss_budget
                out["loss_budget"] = loss_budget.detach()
            # Scale of the gate scores: the budgeted mask is invariant to it, so it is not trained and only drifts;
            # it sets the effective learning rate of the gate (larger scores -> smaller change of z per update).
            out["gate_score_std"] = gate_logits.detach().std()
            if float(gate_cfg.get("logit_l2_weight", 0.0)) > 0:
                # β·mean ℓ²: a finite optimum for the MI term (which grows as m -> 0/1) and a gradient on ℓ that
                # does not pass through the sigmoid, so saturated tokens are pulled back.
                logit_sq = (gate_logits**2).mean()
                total = total + float(gate_cfg.logit_l2_weight) * logit_sq
                out["gate_logit_rms"] = logit_sq.detach().sqrt()
            if float(gate_cfg.get("mi_loss_weight", 0.0)) > 0:
                mi, h_marg, h_cond = self._mask_mutual_information(keep, gate_inputs["view_ids"])
                total = total - float(gate_cfg.mi_loss_weight) * mi
                out["mask_mi"] = mi.detach()
                out["mask_marginal_entropy"] = h_marg
                out["mask_cond_entropy"] = h_cond
        out["action_loss"] = total
        return out

    def _s2_tau(self) -> float:
        """scheme s2_input: gate temperature, linear from temperature to temperature_final over
        temperature_anneal_steps training steps (inference: the value at the current step)."""
        gate_cfg = self.config.framework.eye_gate
        t0 = float(gate_cfg.get("temperature", 1.0))
        t1 = gate_cfg.get("temperature_final", None)
        steps = int(gate_cfg.get("temperature_anneal_steps", 0) or 0)
        if t1 is None or steps <= 0:
            return t0
        return t0 + (float(t1) - t0) * min(1.0, float(self.keep_step) / steps)

    def _s2_input_prepare(self, examples, batch_images, instructions) -> dict:
        """scheme s2_input: one vision-encoder pass, the gate on the pre-LLM image embeddings (detached) and
        the gated embeddings z' = (floor + (1 - floor) m) z."""
        frozen = self.training and bool(getattr(self, "backbone_frozen", False))
        with torch.no_grad() if frozen else nullcontext():
            e = self._embed_inputs(batch_images, instructions)
        view_ids, attn = e["view_ids"], e["attn"].bool()
        visual = view_ids >= 0
        gi = {"final_hidden": e["emb"].detach(), "view_ids": view_ids, "image_grid_thw": e["qi"]["image_grid_thw"],
              "text_mask": (~visual) & attn}
        target = self._gate_target(examples, attn.device)
        if target is not None:
            gi["target"] = target
        keep, logits = self._gate_keep(gi, attn, return_logits=True, temperature=self._s2_tau())
        floor = float(self.config.framework.eye_gate.get("gate_floor", 0.1))
        scale = torch.where(visual, floor + (1 - floor) * keep, torch.ones_like(keep))
        dit_mask = attn & visual if self.dit_visual_only else attn

        def run(scale_or_none, grad=True):
            emb = e["emb"] if scale_or_none is None else e["emb"] * scale_or_none[..., None].to(e["emb"].dtype)
            with torch.no_grad() if (frozen and not grad) else nullcontext():
                return self._project_hidden(self._language_hidden(emb, e["position_ids"], e["attn"]), visual, attn)

        return {"run": run, "gate_inputs": gi, "keep": keep, "logits": logits, "scale": scale, "dit_mask": dit_mask}

    def _s2_input_losses(self, examples, batch_images, instructions, state) -> dict:
        """eye_gate.scheme = s2_input (See Less, arXiv 2606.02735; see QwenDrivePIDefaultConfig.eye_gate)."""
        if self.anchor_enabled:
            raise NotImplementedError("eye_gate.scheme s2_input is not combined with anchors")
        gate_cfg = self.config.framework.eye_gate
        prep = self._s2_input_prepare(examples, batch_images, instructions)
        keep, gi, mask = prep["keep"], prep["gate_inputs"], prep["dit_mask"]
        device, dtype = keep.device, self._head_dtype()
        # ungated: no gradient while the VLM is frozen; gated: always (the gate sits before the LLM)
        embs = {"full": prep["run"](None, grad=False), "gated": prep["run"](prep["scale"])}
        if self.training:
            self.keep_step += 1
        out = {}
        repeat = self.config.trainer.get("repeated_diffusion_steps", None) if self.config.get("trainer") else None
        repeat = int(repeat or self.config.framework.action_model.get("repeated_diffusion_steps", 1))
        actions = torch.as_tensor(np.array([ex["action"] for ex in examples]), device=device, dtype=dtype)
        flow_target = actions[:, -self.action_horizon :, :].repeat(repeat, 1, 1)
        state_t, _ = self._training_states(examples, state, repeat, out, device, dtype)
        noise = torch.randn(flow_target.shape, device=device, dtype=dtype)
        t = self.action_model.sample_time(flow_target.shape[0], device=device, dtype=dtype)
        bias = self._cross_attention_bias(mask, None, dtype).repeat(repeat, 1)

        def flow(name):
            vl = [h.to(dtype).repeat(repeat, 1, 1) for h in embs[name]]
            return self.action_model(vl, flow_target, state_t, encoder_attention_mask=bias, noise=noise, t=t)

        loss_full, loss_gated = flow("full"), flow("gated")
        keep_mean = self._keep_stats(keep, gi["view_ids"])
        loss_budget = ((keep_mean - float(gate_cfg.budget)) ** 2).sum(1).mean()
        out["action_loss"] = (float(gate_cfg.get("full_loss_weight", 1.0)) * loss_full
                              + float(gate_cfg.get("gated_loss_weight", 1.0)) * loss_gated
                              + float(gate_cfg.budget_loss_weight) * loss_budget)
        out.update(loss_full=loss_full.detach(), loss_gated=loss_gated.detach(), loss_budget=loss_budget.detach(),
                   gate_tau=torch.tensor(self._s2_tau()), gate_score_std=prep["logits"].detach().std())
        for v in range(self.num_views):
            out[f"keep_view{v}"] = keep_mean[:, v].mean().detach()
        return out

    def _s2_input_predict(self, examples, batch_images, instructions, state) -> dict:
        """scheme s2_input inference: the gated embeddings. Controls: full (ungated), random (m shuffled per frame)."""
        prep = self._s2_input_prepare(examples, batch_images, instructions)
        keep, gi, mask = prep["keep"], prep["gate_inputs"], prep["dit_mask"]
        dtype = self._head_dtype()
        state_t = torch.as_tensor(state, device=keep.device, dtype=dtype) if state is not None else None
        if self.target_flag and state_t is not None:
            state_t = self._flag_state(state_t, torch.ones(state_t.shape[0], device=keep.device))
        bias = self._cross_attention_bias(mask, None, dtype)
        controls = bool(self.config.framework.eye_gate.get("eval_controls", False))
        # one noise draw shared with the controls (paired comparisons); none without controls (the sampler draws it)
        noise = torch.randn((keep.shape[0], self.action_horizon, self.action_model.action_dim),
                            device=keep.device, dtype=dtype) if controls else None

        def predict(scale):
            pred = self.action_model.predict_action([h.to(dtype) for h in prep["run"](scale)], state_t,
                                                    encoder_attention_mask=bias, noise=noise)
            if self.action_clip is not None:
                pred = pred.clamp(-float(self.action_clip), float(self.action_clip))
            return pred.float().cpu().numpy()

        out = {"keep_maps": self._keep_maps(keep, gi), "normalized_actions": predict(prep["scale"])}
        out["score_maps"] = self._keep_maps(self._frame_standardized(prep["logits"], gi), gi)
        if controls:
            floor = float(self.config.framework.eye_gate.get("gate_floor", 0.1))
            rand = self._shuffled_keep(keep, gi["view_ids"], torch.Generator(device="cpu").manual_seed(0))
            visual = gi["view_ids"] >= 0
            out["control_actions"] = {
                "full": predict(None),
                "random": predict(torch.where(visual, floor + (1 - floor) * rand, torch.ones_like(rand))),
            }
        return out

    def _training_states(self, examples: List[dict], state, repeat: int, out: dict, device, dtype):
        """DiT state of a training batch repeated ``repeat`` times -> (state_t, states). With drive.target_flag:
        state_t has the target dropped with p = target_dropout (and fallback targets, drop_fallback_target) and the
        history dropped with p = history_dropout; states = {"dropped": state_t, "present": (N,) target given,
        "full" / "none": the same with the target given to / withheld from every sample}. Else states = None."""
        state_t = None
        if state is not None:
            state_t = torch.as_tensor(state, device=device, dtype=dtype).repeat(repeat, 1, 1)
        states = None
        if self.target_flag and state_t is not None:
            n = len(examples)
            present = torch.ones(n, device=device)
            if self.target_dropout > 0:
                present = (torch.rand(n, device=device) >= self.target_dropout).float()
            if bool(self.config.framework.drive.get("drop_fallback_target", False)):
                dist = float(self.config.datasets.vla_data.get("target_distance", 25.0))
                xy = np.asarray([ex["meta"]["target_xy"] for ex in examples], dtype=np.float32)
                real = torch.as_tensor(np.linalg.norm(xy, axis=1) >= 0.99 * dist, device=device).float()
                out["target_fallback_frac"] = 1 - real.mean().detach()
                present = present * real
            hist = None
            if self.history_flag and self.history_dropout > 0:
                hist = (torch.rand(n, device=device) >= self.history_dropout).float().repeat(repeat)
            present = present.repeat(repeat)
            # every path sees the same history status; only the target differs (A: dropped / B: given / C: none)
            states = {"dropped": self._flag_state(state_t, present, hist), "present": present,
                      "full": self._flag_state(state_t, torch.ones_like(present), hist),
                      "none": self._flag_state(state_t, torch.zeros_like(present), hist)}
            state_t = states["dropped"]
            out["target_present_frac"] = present.mean().detach()
            if hist is not None:
                out["history_present_frac"] = hist.mean().detach()
        return state_t, states

    def _vlm_keep_losses(self, examples, batch_images, instructions, state) -> dict:
        """eye_gate.scheme = vlm_keep (see QwenDrivePIDefaultConfig.eye_gate)."""
        if self.anchor_enabled:
            raise NotImplementedError("eye_gate.scheme vlm_keep is not combined with anchors")
        gate_cfg = self.config.framework.eye_gate
        prep = self._vlm_keep_prepare(batch_images, instructions, examples)
        gi, attn, visual = prep["gate_inputs"], prep["attention_mask"], prep["visual"]
        keep, gate_logits = self._gate_keep(gi, attn, return_logits=True)  # (B, L), 1 on non-visual tokens
        tau = self._removal_tau()
        hard = torch.where(visual, (keep.detach() >= tau).to(keep.dtype), torch.ones_like(keep))
        if self.training:
            self.keep_step += 1
        device, dtype = keep.device, self._head_dtype()
        embs = {
            "full": prep["run"](None),
            "gated": prep["run"](keep),
            "removed": prep["run"](hard),
        }
        actions = torch.as_tensor(np.array([ex["action"] for ex in examples]), device=device, dtype=dtype)
        flow_target = actions[:, -self.action_horizon :, :]
        repeat = self.config.trainer.get("repeated_diffusion_steps", None) if self.config.get("trainer") else None
        repeat = int(repeat or self.config.framework.action_model.get("repeated_diffusion_steps", 1))
        flow_target = flow_target.repeat(repeat, 1, 1)
        state_t = None
        if state is not None:
            state_t = torch.as_tensor(state, device=device, dtype=dtype).repeat(repeat, 1, 1)
        noise = torch.randn(flow_target.shape, device=device, dtype=dtype)
        t = self.action_model.sample_time(flow_target.shape[0], device=device, dtype=dtype)

        def flow(name, keep_or_none):
            bias = self._cross_attention_bias(attn, keep_or_none, dtype).repeat(repeat, 1)
            vl = [h.to(dtype).repeat(repeat, 1, 1) for h in embs[name]]
            return self.action_model(vl, flow_target, state_t, encoder_attention_mask=bias, noise=noise, t=t)

        out = {
            "loss_full": flow("full", None),
            "loss_gated": flow("gated", keep),
            "loss_removed": flow("removed", hard),  # removed keys -inf, kept tokens unmasked
        }
        weights = {"loss_full": float(gate_cfg.get("full_loss_weight", 1.0)), "loss_gated": 1.0,
                   "loss_removed": float(gate_cfg.get("removed_loss_weight", 1.0))}
        total = sum(weights[k] * v for k, v in out.items())
        out = {k: v.detach() for k, v in out.items()}
        out["removal_tau"] = torch.tensor(tau)
        out["removed_frac"] = (1 - hard[visual]).mean().detach()
        out["gate_score_std"] = gate_logits.detach().std()
        keep_mean = self._keep_stats(keep, gi["view_ids"])
        for v in range(self.num_views):
            out[f"keep_view{v}"] = keep_mean[:, v].mean().detach()
        cur = gi["view_ids"] == self.num_views - 1
        if keep.shape[0] > 1 and bool((cur.sum(1) == cur.sum(1)[0]).all()):
            m_cur = torch.stack([keep[b][cur[b]] for b in range(keep.shape[0])]).detach().float()
            out["keep_xsample_std"] = m_cur.std(0).mean()
            ranks = m_cur.argsort(1).argsort(1).float()
            ranks = ranks - ranks.mean(1, keepdim=True)
            ranks = ranks / ranks.norm(dim=1, keepdim=True).clamp(min=1e-12)
            corr = ranks @ ranks.T
            n = corr.shape[0]
            out["keep_pairwise_rankcorr"] = (corr.sum() - corr.diagonal().sum()) / (n * (n - 1))
        out["action_loss"] = total
        return out

    def _three_path_losses(self, out, total, gate_inputs, attention_mask, vl_embs_list, flow_target, states, repeat,
                           device, dtype, examples: Optional[List[dict]] = None) -> dict:
        """eye_gate.scheme = three_path. One VLM forward; mask on the DiT cross-attention; same (noise, t) for all:
        A  ungated, target dropped with p = drive.target_dropout   -> flow matching      -> VLM + DiT
        B  gated (m fixed), target given                           -> |v_B - sg v_A|^2   -> DiT
        C  gated (m), no target (the gate still sees it)           -> |v_C - sg v_A|^2   -> gate only
        B / C are distilled on the samples whose A path had the target. Inference uses B.
        Ablations: eye_gate.gate_path B (no path C: B trains gate and DiT); eye_gate.mode random_scores (random
        budgeted mask, A and B only); eye_gate.dit_removal topk (B / C see only the top-k tokens of m)."""
        gate_cfg = self.config.framework.eye_gate
        learned = self.gate_mode == "learned"
        gate_on_b = learned and str(gate_cfg.get("gate_path", "C")) == "B"
        gate_in = dict(gate_inputs, final_hidden=gate_inputs["final_hidden"].detach())
        keep, gate_logits = self._gate_keep(gate_in, attention_mask, return_logits=True)
        view_ids = gate_inputs["view_ids"]
        keep_soft = keep  # before removal: budget and keep statistics
        if self.dit_removal == "topk":
            keep = self._topk_keep(keep, view_ids)
        noise = torch.randn(flow_target.shape, device=device, dtype=dtype)
        t = self.action_model.sample_time(flow_target.shape[0], device=device, dtype=dtype)

        ttc_paths = self.ttc_paths if self.ttc_enabled else set()
        lead = self._lead_targets(examples, device) if ttc_paths else None
        ttc_terms = {}

        def run(keep_or_none, embs, state, path=None):
            bias = self._cross_attention_bias(attention_mask, keep_or_none, dtype).repeat(repeat, 1)
            res = self.action_model(embs, flow_target, state, encoder_attention_mask=bias, noise=noise, t=t,
                                    return_velocity=True, return_hidden=path in ttc_paths)
            if path in ttc_paths:
                ttc_terms[path], logs = self._ttc_loss(res[2], lead, prefix=f"_{path}")
                out.update(logs)
            return res[:2]

        loss_a, v_a = run(None, vl_embs_list, states["dropped"], path="A")
        teacher, w = v_a.detach().float(), states["present"]

        def distill(v):
            per = ((v.float() - teacher) ** 2).mean(dim=(1, 2))
            return (per * w).sum() / w.sum().clamp(min=1.0)

        detached = [h.detach() for h in vl_embs_list]
        _, v_b = run(keep if gate_on_b else keep.detach(), detached, states["full"], path="B")
        loss_b = distill(v_b)
        out.update(loss_a=loss_a.detach(), loss_b=loss_b.detach())
        shuffled = self._shuffled_keep(keep.detach(), view_ids)
        budget_term = 0.0
        if learned and str(gate_cfg.get("parameterization", "sigmoid")) != "budgeted" and float(gate_cfg.budget_loss_weight) > 0:
            # sigmoid mask: its mean per frame is pulled to the budget by the penalty (the budgeted one is exact)
            loss_budget = ((self._keep_stats(keep_soft, view_ids) - float(gate_cfg.budget)) ** 2).sum(1).mean()
            budget_term = float(gate_cfg.budget_loss_weight) * loss_budget
            out["loss_budget"] = loss_budget.detach()
        if learned and not gate_on_b:
            _, v_c = run(keep, detached, states["none"], path="C")
            loss_c = distill(v_c)
            # gate only (the trainer drops its DiT gradients); + the TTC readout through the frozen expert (ttc.paths C)
            out["gate_loss"] = loss_c + budget_term + ttc_terms.pop("C", 0.0)
            out["loss_c"] = loss_c.detach()
        elif gate_on_b:
            total = total + budget_term
        with torch.no_grad():  # same loss with the keep values at random places: > loss_c when the placement matters
            if not (learned and not gate_on_b):
                out["loss_c"] = distill(run(keep.detach(), detached, states["none"])[1])  # comparable across runs
            _, v_r = run(shuffled, detached, states["none"])
            out["loss_c_random"] = distill(v_r)
            _, v_n = run(None, detached, states["none"])  # ungated, no target: what C starts from
            out["loss_c_nomask"] = distill(v_n)
            if gate_on_b:
                out["loss_b_random"] = distill(run(shuffled, detached, states["full"])[1])
        if gate_logits is not None:
            out["gate_score_std"] = gate_logits.detach().std()
        keep_mean = self._keep_stats(keep_soft, view_ids)
        for v in range(self.num_views):
            out[f"keep_view{v}"] = keep_mean[:, v].mean().detach()
        if "C" in ttc_terms:  # no gate path C (random_scores / gate_path B): not part of any loss
            ttc_terms.pop("C")
        out["action_loss"] = total + loss_a + loss_b + sum(ttc_terms.values())
        return out

    def _textdrop_losses(self, out, total, gate_inputs, attention_mask, vl_embs_list, flow_target, state_t,
                         query_bias, flow_weight, loss_type, repeat, device, dtype) -> dict:
        """eye_gate.scheme = textdrop (see QwenDrivePIDefaultConfig.eye_gate)."""
        visual = gate_inputs["view_ids"] >= 0
        visual_mask = attention_mask & visual
        gate_in = dict(gate_inputs, final_hidden=gate_inputs["final_hidden"].detach())
        keep, gate_logits = self._gate_keep(gate_in, attention_mask, return_logits=True)
        out["gate_score_std"] = gate_logits.detach().std()
        cur = gate_inputs["view_ids"] == self.num_views - 1
        if keep.shape[0] > 1 and bool((cur.sum(1) == cur.sum(1)[0]).all()):
            m_cur = torch.stack([keep[b][cur[b]] for b in range(keep.shape[0])]).detach().float()
            out["keep_xsample_std"] = m_cur.std(0).mean()
            ranks = m_cur.argsort(1).argsort(1).float()
            ranks = ranks - ranks.mean(1, keepdim=True)
            ranks = ranks / ranks.norm(dim=1, keepdim=True).clamp(min=1e-12)
            corr = ranks @ ranks.T
            n = corr.shape[0]
            out["keep_pairwise_rankcorr"] = (corr.sum() - corr.diagonal().sum()) / (n * (n - 1))
        noise = torch.randn(flow_target.shape, device=device, dtype=dtype)
        t = self.action_model.sample_time(flow_target.shape[0], device=device, dtype=dtype)

        def run(keep_or_none, embs, mask):
            bias = self._cross_attention_bias(mask, keep_or_none, dtype).repeat(repeat, 1)
            return self.action_model(
                embs, flow_target, state_t, encoder_attention_mask=bias, noise=noise, t=t,
                query_bias=query_bias, loss_type=loss_type, return_velocity=True,
            )

        detached = [h.detach() for h in vl_embs_list]
        with torch.no_grad():
            loss_ref, v_ref = run(None, detached, attention_mask)  # ② teacher: ungated, all tokens
        _, v_drop = run(keep, detached, visual_mask)  # ③ gated, no text tokens
        loss_distill = ((v_drop.float() - v_ref.float()) ** 2).mean()
        out["gate_loss"] = flow_weight * loss_distill  # gate only (the trainer drops its DiT gradients)
        loss_gated, _ = run(keep.detach(), vl_embs_list, attention_mask)  # ④ gated, all tokens: VLM + DiT
        out.update(loss_distill=loss_distill.detach(), loss_teacher=loss_ref.detach(), loss_gated=loss_gated.detach())
        keep_mean = self._keep_stats(keep, gate_inputs["view_ids"])
        for v in range(self.num_views):
            out[f"keep_view{v}"] = keep_mean[:, v].mean().detach()
        out["action_loss"] = total + flow_weight * loss_gated
        return out

    # ------------------------------------------------------------------
    # Drift Q-Learning (framework.driftq)
    # ------------------------------------------------------------------
    def _driftq_observe(self, examples: List[dict]) -> dict:
        """One observation batch -> what the actor and the critic read: VLM features (no gradient with freeze_vlm),
        cross-attention mask (gated: keep values, gradient on with actor_grad_to_gate), the DiT state (target given,
        ``history_present`` per example) and the critic's pooled-feature input."""
        dq = self.config.framework.driftq
        batch_images, instructions, state = self._prepare_inputs(examples)
        with torch.no_grad() if bool(dq.get("freeze_vlm", True)) else nullcontext():
            vl_embs_list, attention_mask, gate_inputs = self._encode_vl_hidden_states(batch_images, instructions)
        device, dtype = vl_embs_list[-1].device, self._head_dtype()
        vl_embs_list = [h.to(dtype) for h in vl_embs_list]
        bias, keep = None, None
        if self.gate_enabled:
            gate_target = self._gate_target(examples, device)
            if gate_target is not None:
                gate_inputs["target"] = gate_target
            gate_in = dict(gate_inputs, final_hidden=gate_inputs["final_hidden"].detach())
            keep = self._gate_keep(gate_in, attention_mask)
            if self.dit_removal == "topk":
                keep = self._topk_keep(keep, gate_inputs["view_ids"])
            if not bool(dq.get("actor_grad_to_gate", True)):
                keep = keep.detach()
        bias = self._cross_attention_bias(attention_mask, keep, dtype)
        state_t = torch.as_tensor(state, device=device, dtype=dtype)
        if self.target_flag:
            ones = torch.ones(state_t.shape[0], device=device)
            hist = (torch.tensor([float(e.get("history_present", 1.0)) for e in examples], device=device)
                    if self.history_flag else None)
            state_t = self._flag_state(state_t, ones, hist)
        return {"vl": vl_embs_list, "bias": bias, "state": state_t, "keep": keep, "view_ids": gate_inputs["view_ids"],
                "hidden": gate_inputs["final_hidden"].detach(), "mask": attention_mask}

    def _driftq_act(self, obs: dict, num: int, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One-step actor a = ε + v(ε, t = 0), ``num`` samples per state -> (B, num, H, A)."""
        b = obs["state"].shape[0]
        shape = (b * num, self.action_horizon, self.action_model.action_dim)
        dtype = obs["state"].dtype
        eps = torch.randn(shape, device=obs["state"].device, dtype=dtype) if noise is None else noise.to(dtype)
        rep = lambda x: x.repeat_interleave(num, dim=0)  # noqa: E731
        repeated = {}  # self-attention blocks alias the preceding cross block's entry: repeat each tensor once
        for h in obs["vl"]:
            repeated.setdefault(id(h), rep(h))
        _, v = self.action_model(
            [repeated[id(h)] for h in obs["vl"]], eps, rep(obs["state"]), encoder_attention_mask=rep(obs["bias"]),
            noise=eps,
            t=torch.zeros(b * num, device=eps.device, dtype=dtype), return_velocity=True,
        )
        return (eps + v).unflatten(0, (b, num))

    def _driftq_q(self, critics: nn.ModuleList, feats: list, state: torch.Tensor, action: torch.Tensor,
                  frozen: bool = False) -> torch.Tensor:
        """(2, B') Q values of both critics; ``frozen``: the critics' parameters detached (gradient to the action
        only, for the actor's L_Q)."""
        out = []
        for critic, f in zip(critics, feats):
            if frozen:
                params = {k: v.detach() for k, v in critic.named_parameters()}
                out.append(torch.func.functional_call(critic, params, (f.detach(), state, action)))
            else:
                out.append(critic(f, state, action))
        return torch.stack(out)

    def _driftq_losses(self, examples: List[dict]) -> dict:
        dq = self.config.framework.driftq
        n = int(dq.get("num_samples", 16))
        obs = self._driftq_observe(examples)
        device = obs["state"].device
        b = obs["state"].shape[0]
        data_action = torch.as_tensor(np.stack([np.asarray(ex["action"], np.float32) for ex in examples]),
                                      device=device)[:, -self.action_horizon:]
        reward = torch.as_tensor([float(ex["reward"]) for ex in examples], device=device)
        done = torch.as_tensor([float(ex["done"]) for ex in examples], device=device)
        has_next = torch.as_tensor([float(ex.get("next") is not None) for ex in examples], device=device)
        out = {}

        # critic: clipped double-Q Bellman regression on the dataset action
        feats = [c.features(obs["hidden"], obs["mask"]) for c in self.driftq_critic]
        q_data = self._driftq_q(self.driftq_critic, feats, obs["state"].detach(), data_action)
        with torch.no_grad():
            y = reward.clone()
            nxt = [ex["next"] for ex in examples if ex.get("next") is not None]
            if nxt:
                nobs = self._driftq_observe(nxt)
                a_next = self._driftq_act(nobs, 1)[:, 0]
                tfeats = [c.features(nobs["hidden"], nobs["mask"]) for c in self.driftq_target]
                q_next = self._driftq_q(self.driftq_target, tfeats, nobs["state"], a_next).min(0).values
                full = torch.zeros(b, device=device)
                full[has_next > 0] = q_next
                y = y + float(dq.get("gamma", 0.95)) * (1.0 - done) * has_next * full
            # a transition without a next observation is a truncation: no target unless it ended (done)
            w_td = torch.maximum(has_next, done)
        td = ((q_data - y[None]) ** 2 * w_td[None]).sum(1) / w_td.sum().clamp(min=1.0)
        loss_critic = td.sum()
        out.update(loss_critic=loss_critic.detach(), q_data=q_data.mean().detach(), q_target=y.mean().detach())

        # actor: α·L_drift + L_Q on N one-step samples per state
        actions = self._driftq_act(obs, n)  # (B, N, H, A)
        flat = actions.flatten(2)
        drift = drift_loss(flat, data_action.flatten(1), float(dq.get("drift_temp", 0.5)),
                           None if dq.get("drift_clip") is None else float(dq.drift_clip))
        if str(dq.get("drift_on", "all")) == "expert":
            w_drift = torch.as_tensor([float(ex.get("meta", {}).get("source") == "expert") for ex in examples],
                                      device=device)
        else:
            w_drift = torch.ones(b, device=device)
        loss_drift = (drift * w_drift).sum() / w_drift.sum().clamp(min=1.0)
        rep = lambda x: x.repeat_interleave(n, dim=0)  # noqa: E731
        q_pi = self._driftq_q(self.driftq_critic, [rep(f) for f in feats], rep(obs["state"]), actions.flatten(0, 1),
                              frozen=True).mean(0)
        loss_q = -q_pi.mean()
        if bool(dq.get("q_normalize", False)):
            loss_q = loss_q / q_pi.detach().abs().mean().clamp(min=1e-6)
        if self.training:
            self.driftq_step += 1
        q_on = float(int(self.driftq_step) > int(dq.get("q_warmup_steps", 0)))
        loss_actor = float(dq.get("alpha", 10.0)) * loss_drift + q_on * loss_q
        out.update(loss_drift=loss_drift.detach(), loss_q=loss_q.detach(), q_pi=q_pi.mean().detach(),
                   q_on=torch.tensor(q_on),
                   action_spread=flat.std(1).mean().detach(), reward=reward.mean().detach(), done_frac=done.mean())
        if obs["keep"] is not None:
            keep_mean = self._keep_stats(obs["keep"].detach(), obs["view_ids"])
            for v in range(keep_mean.shape[1]):
                out[f"keep_view{v}"] = keep_mean[:, v].mean()
        out["action_loss"] = loss_actor + float(dq.get("critic_loss_weight", 1.0)) * loss_critic
        return out

    @torch.no_grad()
    def driftq_update_target(self) -> None:
        """Polyak update of the target critics (the trainer calls it after every optimizer step)."""
        if not self.driftq_enabled:
            return
        tau = float(self.config.framework.driftq.get("tau", 0.005))
        for t, p in zip(self.driftq_target.parameters(), self.driftq_critic.parameters()):
            t.mul_(1.0 - tau).add_(p.detach(), alpha=tau)

    # ------------------------------------------------------------------
    # Lead-object / TTC readout (framework.ttc)
    # ------------------------------------------------------------------
    @staticmethod
    def _lead_targets(examples: List[dict], device) -> torch.Tensor:
        """(B, 5) pai_av_drive.LEAD_NAMES [valid, has_lead, gap_m, closing_mps, inv_ttc]; valid 0 without labels."""
        rows = [np.asarray(ex.get("meta", {}).get("lead", np.zeros(5)), dtype=np.float32) for ex in examples]
        return torch.as_tensor(np.stack(rows), device=device)

    def _ttc_raw(self, hidden: torch.Tensor) -> torch.Tensor:
        """Future-token DiT output (B, T, D) -> (B, 4) [has_lead logit, gap / max_range, closing / 10, inv_ttc]."""
        return self.ttc_head(hidden.mean(1).to(self.ttc_head[1].weight.dtype)).float()

    def _ttc_loss(self, hidden: torch.Tensor, targets: torch.Tensor, prefix: str = "") -> tuple:
        """TTC readout loss on ``hidden`` (B·repeat, T, D) against ``targets`` (B, 5) -> (loss, scalar logs)."""
        repeat = hidden.shape[0] // targets.shape[0]
        tgt = targets.repeat(repeat, 1)
        raw = self._ttc_raw(hidden)
        valid, lead = tgt[:, 0], tgt[:, 0] * tgt[:, 1]
        max_range = float(self.config.framework.ttc.get("max_range_m", 80.0))
        n_valid, n_lead = valid.sum().clamp(min=1.0), lead.sum().clamp(min=1.0)
        l_has = (F.binary_cross_entropy_with_logits(raw[:, 0], tgt[:, 1], reduction="none") * valid).sum() / n_valid
        l_gap = (((raw[:, 1] - tgt[:, 2] / max_range) ** 2) * lead).sum() / n_lead
        l_close = (F.smooth_l1_loss(raw[:, 2], tgt[:, 3] / 10.0, reduction="none") * lead).sum() / n_lead
        l_inv = (((raw[:, 3] - tgt[:, 4]) ** 2) * valid).sum() / n_valid
        loss = float(self.config.framework.ttc.get("loss_weight", 0.1)) * (l_has + l_gap + l_close + l_inv)
        logs = {f"ttc{prefix}_has_lead": l_has.detach(), f"ttc{prefix}_gap": l_gap.detach(),
                f"ttc{prefix}_closing": l_close.detach(), f"ttc{prefix}_inv_ttc": l_inv.detach()}
        return loss, logs

    def _ttc_decode(self, hidden: torch.Tensor) -> np.ndarray:
        """(B, 4) [p_lead, gap_m, closing_mps, inv_ttc] for evaluation / closed-loop logs."""
        raw = self._ttc_raw(hidden)
        max_range = float(self.config.framework.ttc.get("max_range_m", 80.0))
        dec = torch.stack([raw[:, 0].sigmoid(), raw[:, 1] * max_range, raw[:, 2] * 10.0, raw[:, 3]], dim=1)
        return dec.cpu().numpy()

    @staticmethod
    def _probe_targets(examples: List[dict], device) -> torch.Tensor:
        """(B, 3) probe targets from the ground-truth future positions: final lateral offset / 10 m, lateral at
        1.5 s / 10 m, final heading (rad, from the last segment)."""
        rows = []
        for ex in examples:
            xy = np.asarray(ex["meta"]["action_xy"], dtype=np.float64)
            k = min(15, len(xy) - 1)
            d = xy[-1] - xy[-2]
            rows.append([xy[-1, 1] / 10.0, xy[k, 1] / 10.0, np.arctan2(d[1], d[0])])
        return torch.as_tensor(np.asarray(rows, dtype=np.float32), device=device)

    def _predict(self, examples: List[dict]) -> dict:
        batch_images, instructions, state = self._prepare_inputs(examples)
        if self.vlm_keep:
            return self._vlm_keep_predict(examples, batch_images, instructions, state)
        if self.s2_input:
            return self._s2_input_predict(examples, batch_images, instructions, state)
        vl_embs_list, attention_mask, gate_inputs = self._encode_vl_hidden_states(batch_images, instructions)

        device, dtype = vl_embs_list[-1].device, self._head_dtype()
        gate_target = self._gate_target(examples, device)
        if gate_target is not None:
            gate_inputs["target"] = gate_target
        vl_embs_list = [h.to(dtype) for h in vl_embs_list]
        state_t = torch.as_tensor(state, device=device, dtype=dtype) if state is not None else None
        state_none = state_nohist = None
        if self.target_flag and state_t is not None:  # inference: target given; the controls also run without it
            ones = torch.ones(state_t.shape[0], device=device)
            raw = state_t
            # an example's "history_present" 0 withholds its ego history, as the "nohistory" control does
            hist = (torch.tensor([float(e.get("history_present", 1.0)) for e in examples], device=device)
                    if self.history_flag else None)
            state_t, state_none = self._flag_state(raw, ones, hist), self._flag_state(raw, torch.zeros_like(ones), hist)
            state_nohist = self._flag_state(raw, ones, torch.zeros_like(ones)) if self.history_flag else None

        out = {}
        diag_div = {}
        if self.diagnostics:  # image-token feature diversity at the probed DiT inputs (collapse monitor, any scheme)
            img_cur = attention_mask & (gate_inputs["view_ids"] == gate_inputs["view_ids"].max())
            for i in self.probe_blocks:
                diag_div.update(self._token_diversity(vl_embs_list[i].float(), img_cur, f"block{i}"))
        encoder_mask = attention_mask
        probe = None
        if "kept" in gate_inputs:  # token pruning: the selection on the full token grid (1 kept, 0 pruned)
            out["keep_maps"] = self._keep_maps(gate_inputs["kept"].float(), {"view_ids": gate_inputs["full_view_ids"],
                                                                          "image_grid_thw": gate_inputs["image_grid_thw"]})
        if self.gate_enabled:
            keep, logits = self._gate_keep(gate_inputs, attention_mask, return_logits=True)
            if self.dit_removal == "topk":
                keep = self._topk_keep(keep, gate_inputs["view_ids"])
            encoder_mask = self._cross_attention_bias(attention_mask, keep, dtype)
            out["keep_maps"] = self._keep_maps(keep, gate_inputs)
            if logits is not None:
                out["score_maps"] = self._keep_maps(self._frame_standardized(logits, gate_inputs), gate_inputs)
            probe = CrossAttentionProbe(self.action_model.model, self.cross_layer_ids)
            probe.__enter__()
        # eval controls of the soft mask (see _soft_mask_controls), paired with the main prediction by its noise
        controls = (self.gate_enabled and self.gate_mode in ("learned", "random_scores") and not self.anchor_enabled
                    and bool(self.config.framework.eye_gate.get("eval_controls", False)))
        noise = torch.randn((len(examples), self.action_horizon, self.action_model.action_dim),
                            device=device, dtype=dtype) if controls else None
        if self.anchor_enabled:
            logits = self.anchor_classifier(gate_inputs["query_hidden"].to(self.anchor_classifier[0].weight.dtype))
            reference, ids, weights = self._anchor_reference(logits)
            out.update(
                anchor_reference=reference.float().cpu().numpy(),
                anchor_ids=ids.cpu().numpy(),
                anchor_weights=weights.float().cpu().numpy(),
                anchor_top1=logits.argmax(-1).cpu().numpy(),
            )
            if self.anchor_space == "control":  # positions of the reference / every anchor for eval and plots
                v0 = self._current_speed(examples, device)
                zero = torch.zeros(reference.shape[0], 1, 2, device=device)
                out["anchor_reference"] = torch.cat([zero, self._to_metres(reference, v0)], 1).float().cpu().numpy()
                anchors_m = self._to_metres(self.anchors[None].expand(reference.shape[0], -1, -1, -1), v0)
                zero_k = torch.zeros(*anchors_m.shape[:2], 1, 2, device=device)
                out["anchor_xy"] = torch.cat([zero_k, anchors_m], 2).float().cpu().numpy()
            if self.anchor_stage == 1:
                pred_m = reference
            else:
                query_bias = self.anchor_embed(self._normalize_actions(reference).to(self.anchor_embed[0].weight.dtype))
                residual = self.action_model.predict_action(
                    vl_embs_list, state_t, encoder_attention_mask=encoder_mask, query_bias=query_bias
                )
                pred_m = reference + residual.float() * self.residual_std
            pred_actions = self._normalize_actions(pred_m)
        else:
            diag = self.diagnostics and not self.gate_enabled
            if self.head_objective == "regress" or diag:  # paired controls share the noise of the main prediction
                noise = torch.randn((len(examples), self.action_horizon, self.action_model.action_dim),
                                    device=device, dtype=dtype) if noise is None else noise
            if diag:
                img_keys = attention_mask & (gate_inputs["view_ids"] == gate_inputs["view_ids"].max())  # current frame
                diag_probe = CrossAttentionProbe(self.action_model.model, self.cross_layer_ids, stats=True, key_mask=img_keys)
                diag_probe.__enter__()
            pred_actions = self._head_predict(vl_embs_list, state_t, encoder_mask, noise)
            if self.ttc_enabled:
                pred_actions, ttc_hidden = pred_actions
                out["lead_pred"] = self._ttc_decode(ttc_hidden)
            if diag:
                diag_probe.__exit__()
                visual_all = (gate_inputs["view_ids"] >= 0) & attention_mask
                vis_mass = (diag_probe.mean() * visual_all).sum(1)
                stats = diag_probe.stat_means()
                scalars = {f"attn_{k}": v.float().cpu().numpy() for k, v in stats.items()}
                scalars["attn_image_mass"] = vis_mass.float().cpu().numpy()
                for i in self.probe_blocks:
                    x = vl_embs_list[i].float()
                    scalars.update(self._token_diversity(x, img_keys, f"block{i}"))
                    out.setdefault("probe_preds", {})[f"block{i}"] = (
                        self.probes[str(i)](x, visual_all).float().cpu().numpy())
                out["diag_scalars"] = scalars
                black = [[Image.new("RGB", img.size) for img in frames] for frames in batch_images]
                vl_black, mask_black, _ = self._encode_vl_hidden_states(black, instructions)
                pred = self._head_predict([h.to(dtype) for h in vl_black], state_t, mask_black, noise)
                if self.ttc_enabled:
                    pred = pred[0]
                out["control_actions"] = {"noimage": pred.float().cpu().numpy()}
        if probe is not None:
            probe.__exit__()
            self._add_attention_outputs(out, probe.mean(), gate_inputs, attention_mask, "")
            gate_cfg = self.config.framework.eye_gate
            if self.gate_mode == "learned" and str(gate_cfg.get("scheme", "standard")) == "textdrop":
                # the gate's training path ③: gated, text tokens hidden from the DiT
                visual_mask = attention_mask & (gate_inputs["view_ids"] >= 0)
                with CrossAttentionProbe(self.action_model.model, self.cross_layer_ids) as probe_td:
                    drop = self.action_model.predict_action(
                        vl_embs_list, state_t, encoder_attention_mask=self._cross_attention_bias(visual_mask, keep, dtype)
                    )
                self._add_attention_outputs(out, probe_td.mean(), gate_inputs, attention_mask, "_textdrop")
                out["normalized_actions_textdrop"] = drop.float().cpu().numpy()
        if controls:
            out["control_actions"] = self._soft_mask_controls(vl_embs_list, state_t, attention_mask, gate_inputs, keep, noise,
                                                              state_none, state_nohist)
            # noimage: every input frame replaced by a black frame of the same size (VLM re-run, no mask): whether the
            # policy uses the image at all, including through the text tokens that attend to it inside the VLM
            black = [[Image.new("RGB", img.size) for img in frames] for frames in batch_images]
            vl_black, mask_black, _ = self._encode_vl_hidden_states(black, instructions)
            pred = self.action_model.predict_action(
                [h.to(dtype) for h in vl_black], state_t, encoder_attention_mask=mask_black, noise=noise
            )
            if self.action_clip is not None:
                pred = pred.clamp(-float(self.action_clip), float(self.action_clip))
            out["control_actions"]["noimage"] = pred.float().cpu().numpy()
        if diag_div and "diag_scalars" not in out:
            out["diag_scalars"] = diag_div
        if self.action_clip is not None:
            pred_actions = pred_actions.clamp(-float(self.action_clip), float(self.action_clip))
        out["normalized_actions"] = pred_actions.float().cpu().numpy()
        return out

    def _head_predict(self, vl_embs_list, state_t, encoder_mask, noise):
        """Sampled actions: flow -> num_inference_timesteps Euler steps from noise; regress -> one step from x = 0.
        With ttc: (actions, future-token output of the last step)."""
        # return_hidden only when needed: the closed-loop driver wraps predict_action in samplers without it
        extra = {"return_hidden": True} if self.ttc_enabled else {}
        if self.head_objective != "regress":
            return self.action_model.predict_action(vl_embs_list, state_t, encoder_attention_mask=encoder_mask, noise=noise,
                                                    **extra)
        steps = self.action_model.num_inference_timesteps
        self.action_model.num_inference_timesteps = 1
        try:
            return self.action_model.predict_action(
                vl_embs_list, state_t, encoder_attention_mask=encoder_mask, noise=torch.zeros_like(noise), **extra,
            )
        finally:
            self.action_model.num_inference_timesteps = steps

    @staticmethod
    def _token_diversity(x: torch.Tensor, mask: torch.Tensor, name: str) -> dict:
        """Per sample: mean pairwise cosine of the masked tokens and the share of their energy in the token mean."""
        cos, share = [], []
        for b in range(x.shape[0]):
            t = x[b][mask[b]]
            if len(t) > 512:
                t = t[torch.linspace(0, len(t) - 1, 512, device=t.device).long()]
            u = torch.nn.functional.normalize(t, dim=-1)
            c = u @ u.T
            n = len(t)
            cos.append(float((c.sum() - n) / max(n * (n - 1), 1)))
            share.append(float(t.mean(0).pow(2).sum() * n / t.pow(2).sum().clamp_min(1e-12)))
        return {f"feat_cos_{name}": np.array(cos), f"feat_shared_{name}": np.array(share)}

    @staticmethod
    def _shuffled_keep(keep: torch.Tensor, view_ids: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        """Per frame, the keep values moved to random token positions (same values, so the same budget / contrast)."""
        visual = view_ids >= 0
        out = keep.clone()
        for b in range(keep.shape[0]):
            for v in view_ids[b][visual[b]].unique():
                idx = (view_ids[b] == v).nonzero().squeeze(1)
                out[b, idx] = keep[b, idx[torch.randperm(len(idx), generator=gen).to(idx.device)]]
        return out

    def _soft_mask_controls(self, vl_embs_list, state_t, attention_mask, gate_inputs, keep, noise, state_none=None,
                            state_nohist=None) -> dict:
        """Eval controls of the soft mask on the DiT cross-attention, with the noise of the main prediction:
        full     no mask;
        random   per frame, the learned keep values shuffled over the frame's tokens (same values, random places);
        mirror   the mask the gate gives for the target mirrored left / right (y -> -y; target queries only);
        blind    every image token removed (keep 0): how much the policy uses the image at all;
        with a target flag in the state (state_none: target dropped), also without the target in the DiT:
        notarget        no mask;  gate_only  the learned mask (the target reaches the policy only through it);
        gate_only_random  the learned keep values at random places."""
        dtype = self._head_dtype()
        rand = self._shuffled_keep(keep, gate_inputs["view_ids"], torch.Generator(device="cpu").manual_seed(0))
        blind = torch.where(gate_inputs["view_ids"] >= 0, torch.zeros_like(keep), torch.ones_like(keep))
        masks = [("full", None), ("random", rand), ("blind", blind)]
        if self.dit_removal == "none":  # DiT-side removal without retraining: top-k of m kept (soft m / unmasked)
            masks += [("topk_soft", self._topk_keep(keep, gate_inputs["view_ids"])),
                      ("topk_hard", self._topk_keep(keep, gate_inputs["view_ids"], soft=False))]
        if "target" in gate_inputs and self.gate_mode == "learned":
            flip = torch.ones(gate_inputs["target"].shape[1], device=keep.device)
            flip[1] = -1.0
            masks.append(("mirror", self._gate_keep(dict(gate_inputs, target=gate_inputs["target"] * flip), attention_mask)))
        runs = [(name, mask, state_t) for name, mask in masks]
        if state_none is not None:
            runs += [("notarget", None, state_none), ("gate_only", keep, state_none), ("gate_only_random", rand, state_none)]
        if state_nohist is not None:  # ego history (except the current speed) withheld, mask and target as in inference
            runs += [("nohistory", keep, state_nohist)]
        out = {}
        for name, mask, state in runs:
            pred = self.action_model.predict_action(
                vl_embs_list, state, encoder_attention_mask=self._cross_attention_bias(attention_mask, mask, dtype),
                noise=noise,
            )
            if self.action_clip is not None:
                pred = pred.clamp(-float(self.action_clip), float(self.action_clip))
            out[name] = pred.float().cpu().numpy()
        return out

    def _vlm_keep_predict(self, examples, batch_images, instructions, state) -> dict:
        """Inference path B: tokens with m < removal_threshold removed in the VLM and the DiT, others unmasked."""
        prep = self._vlm_keep_prepare(batch_images, instructions, examples)
        gi, attn, visual = prep["gate_inputs"], prep["attention_mask"], prep["visual"]
        keep, logits = self._gate_keep(gi, attn, return_logits=True)
        hard = torch.where(visual, (keep >= self._removal_tau()).to(keep.dtype), torch.ones_like(keep))
        dtype = self._head_dtype()
        vl = [h.to(dtype) for h in prep["run"](hard)]
        state_t = torch.as_tensor(state, device=keep.device, dtype=dtype) if state is not None else None
        out = {"keep_maps": self._keep_maps(keep, gi), "removed_maps": self._keep_maps(1 - hard, gi)}
        out["score_maps"] = self._keep_maps(self._frame_standardized(logits, gi), gi)
        controls = bool(self.config.framework.eye_gate.get("eval_controls", False)) and self.gate_mode == "learned"
        # one noise draw shared with the eval controls (paired comparisons)
        noise = torch.randn((hard.shape[0], self.action_horizon, self.action_model.action_dim),
                            device=hard.device, dtype=dtype) if controls else None
        with CrossAttentionProbe(self.action_model.model, self.cross_layer_ids) as probe:
            pred = self.action_model.predict_action(
                vl, state_t, encoder_attention_mask=self._cross_attention_bias(attn, hard, dtype), noise=noise
            )
        self._add_attention_outputs(out, probe.mean(), gi, attn, "")
        if self.action_clip is not None:
            pred = pred.clamp(-float(self.action_clip), float(self.action_clip))
        out["normalized_actions"] = pred.float().cpu().numpy()
        if controls:
            out["control_actions"] = self._vlm_keep_controls(prep, hard, state_t, noise)
        return out

    def _vlm_keep_controls(self, prep: dict, hard: torch.Tensor, state_t, noise: torch.Tensor) -> dict:
        """Eval controls of the inference path B, with the noise of the main prediction (paired comparisons):
        full     no token removed (the policy without the mask, i.e. without the gate's target information);
        random   per frame, as many tokens kept as the learned mask keeps, chosen at random;
        mirror   the mask the gate gives for the target mirrored left / right (y -> -y; target queries only)."""
        gi, attn, visual = prep["gate_inputs"], prep["attention_mask"], prep["visual"]
        dtype = self._head_dtype()
        gen = torch.Generator(device="cpu").manual_seed(0)
        rand = torch.ones_like(hard)
        for b in range(hard.shape[0]):
            for v in gi["view_ids"][b][visual[b]].unique():
                idx = (gi["view_ids"][b] == v).nonzero().squeeze(1)
                n_keep = int(hard[b, idx].sum())
                kept = idx[torch.randperm(len(idx), generator=gen)[:n_keep].to(idx.device)]
                rand[b, idx] = 0
                rand[b, kept] = 1
        masks = [("full", None), ("random", rand)]
        if "target" in gi:
            flip = torch.ones(gi["target"].shape[1], device=gi["target"].device)
            flip[1] = -1.0
            keep_m = self._gate_keep(dict(gi, target=gi["target"] * flip), attn)
            masks.append(("mirror", torch.where(visual, (keep_m >= self._removal_tau()).to(keep_m.dtype),
                                                torch.ones_like(keep_m))))
        out = {}
        for name, mask in masks:
            vl = [h.to(dtype) for h in prep["run"](mask)]
            pred = self.action_model.predict_action(
                vl, state_t, encoder_attention_mask=self._cross_attention_bias(attn, mask, dtype), noise=noise
            )
            if self.action_clip is not None:
                pred = pred.clamp(-float(self.action_clip), float(self.action_clip))
            out[name] = pred.float().cpu().numpy()
        return out

    def _frame_standardized(self, logits: torch.Tensor, gate_inputs: dict) -> torch.Tensor:
        """Gate scores (concatenated visual tokens of the batch) -> (B, L) with each frame's scores standardised
        (the z of budgeted_keep), 0 on non-visual tokens."""
        view_ids = gate_inputs["view_ids"]
        visual = view_ids >= 0
        z = torch.zeros(view_ids.shape, dtype=torch.float32, device=view_ids.device)
        z[visual] = logits.float()
        for b in range(z.shape[0]):
            for v in view_ids[b][visual[b]].unique():
                sel = view_ids[b] == v
                z[b, sel] = (z[b, sel] - z[b, sel].mean()) / (z[b, sel].std() + 1e-6)
        return z

    def _add_attention_outputs(self, out: dict, attn: torch.Tensor, gate_inputs: dict, attention_mask, suffix: str):
        """Per-frame maps of the DiT cross-attention mass and its share on the text tokens."""
        visual = gate_inputs["view_ids"] >= 0
        out[f"attn_maps{suffix}"] = self._keep_maps(attn, gate_inputs)
        out[f"attn_text_mass{suffix}"] = (attn * ((~visual) & attention_mask)).sum(1).float().cpu().numpy()

    def _keep_maps(self, keep: torch.Tensor, gate_inputs: dict) -> List[List[np.ndarray]]:
        """Per sample, per frame keep map of shape (h, w) in merged-token units (for visualisation)."""
        merge = int(self.qwen_vl_interface.processor.image_processor.merge_size)
        grids = gate_inputs["image_grid_thw"].view(keep.shape[0], -1, 3)
        maps = []
        for b in range(keep.shape[0]):
            frames = []
            for v in range(grids.shape[1]):
                _, h, w = (int(x) for x in grids[b, v])
                values = keep[b][gate_inputs["view_ids"][b] == v]
                frames.append(values.float().cpu().numpy().reshape(h // merge, w // merge))
            maps.append(frames)
        return maps

    @torch.inference_mode()
    def predict_action(self, examples: List[dict] = None, **kwargs) -> dict:
        """Returns ``normalized_actions`` (B, action_horizon, action_dim), clamped only if ``action_clip`` is set."""
        if type(examples) is not list:
            examples = [examples]
        return self._predict(examples)
