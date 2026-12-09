"""Smoke test for the QwenDrivePI framework on a tiny random Qwen-Drive-format checkpoint (CPU).

The checkpoint mimics Qwen/Qwen-Drive-1.0-4B: top-level ``model_type: qwen_drive`` with the
Qwen3.5 config under ``vlm_config`` and VLM weights stored with a ``vlm.`` prefix.
Tokenizer / processor files are fetched from the hub (weights are not).
"""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("transformers without Qwen3.5", allow_module_level=True)

from PIL import Image
from safetensors.torch import save_file

QWEN_DRIVE_ID = "Qwen/Qwen-Drive-1.0-4B"
PROCESSOR_FILES = [
    "chat_template.jinja",
    "chat_template.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def _tiny_vlm_config(real_cfg: dict) -> dict:
    vlm = json.loads(json.dumps(real_cfg["vlm_config"]))
    text = vlm["text_config"]
    text.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    text["rope_parameters"]["mrope_section"] = [1, 1, 0]
    vlm["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    return vlm


@pytest.fixture(scope="module")
def tiny_qwen_drive_dir(tmp_path_factory):
    from huggingface_hub import hf_hub_download
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    out = tmp_path_factory.mktemp("Qwen-Drive-tiny")
    try:
        for name in PROCESSOR_FILES + ["config.json"]:
            src = hf_hub_download(QWEN_DRIVE_ID, name)
            (out / name).write_bytes(open(src, "rb").read())
    except Exception as e:  # pragma: no cover - offline
        pytest.skip(f"cannot fetch {QWEN_DRIVE_ID} processor files: {e}")

    real_cfg = json.loads((out / "config.json").read_text())
    real_cfg["vlm_config"] = _tiny_vlm_config(real_cfg)
    (out / "config.json").write_text(json.dumps(real_cfg))

    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(**real_cfg["vlm_config"]))
    state = {f"vlm.{k}": v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(out / "model.safetensors"))
    return out, model


def _make_cfg(base_vlm: str, eye_gate: dict = None, anchor: dict = None, drive: dict = None):
    return OmegaConf.create(
        {
            "framework": {
                "name": "QwenDrivePI",
                "qwenvl": {"base_vlm": base_vlm, "attn_implementation": "sdpa"},
                "drive": {"current_image_pixels": 128 * 64, "history_image_pixels": 64 * 32, **(drive or {})},
                "eye_gate": eye_gate or {"enabled": False},
                "anchor": anchor or {"enabled": False},
            },
            "datasets": {"vla_data": {}},
            "trainer": {"repeated_diffusion_steps": 2},
        }
    )


def _sample(rng):
    frames = [Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)) for _ in range(2)]
    return {
        "image": frames,
        "state": rng.uniform(-1, 1, (5, 10)).astype(np.float32),
        "action": rng.uniform(-1, 1, (10, 2)).astype(np.float32),
    }


def test_vlm_weights_loaded(tiny_qwen_drive_dir):
    from starVLA.model.modules.vlm.QwenDrive import load_qwen_drive_vlm

    path, ref = tiny_qwen_drive_dir
    loaded = load_qwen_drive_vlm(str(path), dtype=torch.float32)
    ref_sd, sd = ref.state_dict(), loaded.state_dict()
    for k in ref_sd:
        assert torch.equal(ref_sd[k], sd[k]), k


def test_forward_and_predict(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    model = build_framework(_make_cfg(str(path))).float()
    # DiT depth follows the VLM depth; interleaving -> projectors only on cross-attention blocks.
    assert len(model.action_model.model.transformer_blocks) == 4
    assert model.cross_layer_ids == [0, 2]
    assert model.vlm_layer_ids == [1, 3]

    rng = np.random.default_rng(0)
    batch = [_sample(rng), _sample(rng)]
    batch[1]["lang"] = "turn left at the intersection"
    loss = model(batch)["action_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    # proj_out_* (unused DiT output path) are frozen; lm_head / mtp are LM-only.
    # Everything else, incl. the last VLM layer, must receive gradients.
    assert not any(p.requires_grad for n, p in model.named_parameters() if ".proj_out_" in n)
    allowed = ("qwen_vl_interface.model.lm_head", "qwen_vl_interface.model.mtp")
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not [n for n in unused if not n.startswith(allowed)], unused

    model.eval()
    out = model.predict_action([_sample(rng)])["normalized_actions"]
    assert out.shape == (1, 10, 2)
    assert np.all(np.isfinite(out))


def test_eye_gate(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    model = build_framework(_make_cfg(str(path), {"enabled": True, "mode": "learned"})).float()
    rng = np.random.default_rng(0)
    batch = [_sample(rng), _sample(rng)]
    out = model(batch)
    for key in ("loss_gated", "loss_full", "loss_budget", "keep_view0", "keep_view1"):
        assert key in out, key
    # gate starts around init_keep (0.2) and, with a random output layer, already depends on the input
    assert abs(out["keep_view0"].item() - 0.2) < 0.1 and abs(out["keep_view1"].item() - 0.2) < 0.1
    assert "mask_mi" not in out  # mi_loss_weight defaults to 0
    out["action_loss"].backward()
    assert all(p.grad is not None for p in model.eye_gate.parameters())

    # keep maps are split per frame following the image grids (history frame has the smaller pixel budget)
    model.eval()
    pred = model.predict_action([_sample(rng)])
    maps = pred["keep_maps"][0]
    assert len(maps) == 2 and maps[0].size < maps[1].size
    assert maps[1].std() > 0


def test_eye_gate_mutual_information(tiny_qwen_drive_dir):
    """I(m; x) = H(mean m) − mean H(m): ≥ 0, 0 for input-independent masks, and its gradient reaches the gate."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    model = build_framework(
        _make_cfg(str(path), {"enabled": True, "mode": "learned", "mi_loss_weight": 0.1})
    ).float()
    rng = np.random.default_rng(0)
    out = model([_sample(rng) for _ in range(3)])
    for key in ("mask_mi", "mask_marginal_entropy", "mask_cond_entropy"):
        assert key in out, key
    assert out["mask_mi"].item() >= 0
    assert torch.isclose(out["mask_mi"], out["mask_marginal_entropy"] - out["mask_cond_entropy"], atol=1e-6)

    # input-independent masks (uniform, or a fixed spatial pattern) give I = 0 with a zero gradient
    view_ids = torch.tensor([[-1, 0, 0, 1, 1, 1]] * 4)
    pattern = torch.tensor([1.0, 0.3, 0.9, 0.2, 0.5, 0.7])
    for fixed in (torch.full((4, 6), 0.2), pattern.repeat(4, 1)):
        keep = fixed.clone().requires_grad_(True)
        mi, _, _ = model._mask_mutual_information(keep, view_ids)
        mi.backward()
        assert abs(mi.item()) < 1e-6 and keep.grad.abs().max().item() < 1e-6
    # an input-dependent mask has I > 0
    keep = torch.tensor([[1.0, 0.1, 0.9, 0.9, 0.1, 0.5], [1.0, 0.9, 0.1, 0.1, 0.9, 0.5]] * 2)
    assert model._mask_mutual_information(keep, view_ids)[0].item() > 0.5


def test_eye_gate_logit_l2_without_budget(tiny_qwen_drive_dir):
    """Budget loss off, β·mean ℓ² on: the L2 gradient reaches a saturated gate (it bypasses the sigmoid)."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    cfg = {"enabled": True, "mode": "learned", "budget_loss_weight": 0.0, "mi_loss_weight": 0.1, "logit_l2_weight": 1e-3}
    model = build_framework(_make_cfg(str(path), cfg)).float()
    rng = np.random.default_rng(0)
    batch = [_sample(rng) for _ in range(2)]
    out = model(batch)
    assert "loss_budget" not in out and "gate_logit_rms" in out and "mask_mi" in out

    # saturate the gate fully closed (ℓ ≈ -30): only the L2 term still moves the output bias
    with torch.no_grad():
        model.eye_gate.fc2.weight.zero_()
        model.eye_gate.fc2.bias.fill_(-30.0)
    out = model(batch)
    assert abs(out["gate_logit_rms"].item() - 30.0) < 1e-3
    out["action_loss"].backward()
    assert model.eye_gate.fc2.bias.grad.item() < -1e-3  # descent raises the bias back towards 0


def test_eye_gate_open_matches_ungated(tiny_qwen_drive_dir):
    """A gate fixed fully open (uniform, keep = 1 -> bias 0) must reproduce the ungated model exactly."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    torch.manual_seed(0)
    plain = build_framework(_make_cfg(str(path))).float().eval()
    gated = build_framework(_make_cfg(str(path), {"enabled": True, "mode": "uniform", "budget": 1.0})).float().eval()
    gated.load_state_dict(plain.state_dict())
    sample = _sample(np.random.default_rng(1))
    torch.manual_seed(123)
    a = plain.predict_action([sample])["normalized_actions"]
    torch.manual_seed(123)
    b = gated.predict_action([sample])["normalized_actions"]
    assert np.allclose(a, b, atol=1e-5)
    # and closing it changes the prediction
    closed = build_framework(_make_cfg(str(path), {"enabled": True, "mode": "uniform", "budget": 1e-6})).float().eval()
    closed.load_state_dict(plain.state_dict())
    torch.manual_seed(123)
    c = closed.predict_action([sample])["normalized_actions"]
    assert not np.allclose(a, c, atol=1e-3)


def test_text_first_visual_only_gate_distill(tiny_qwen_drive_dir):
    """[text, images] order, DiT cross-attention on visual tokens only, gate trained only by the distillation loss."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    gate = {"enabled": True, "mode": "learned", "parameterization": "budgeted", "budget_loss_weight": 0.0,
            "gated_loss": "distill", "gated_grad": "gate"}
    model = build_framework(_make_cfg(str(path), gate, drive={"text_first": True, "dit_visual_only": True})).float()
    rng = np.random.default_rng(0)
    batch = [_sample(rng), _sample(rng)]

    images, instructions, _ = model._prepare_inputs(batch)
    _, attn, gi = model._encode_vl_hidden_states(images, instructions)
    visual = gi["view_ids"] >= 0
    assert torch.equal(attn, attn & visual) and attn.any()  # the expert sees visual tokens only
    pos = torch.arange(visual.shape[1])[None].expand_as(visual)
    first_visual = pos[visual.cumsum(1) == 1].view(-1)
    assert gi["text_mask"].any(1).all()
    assert bool((pos[gi["text_mask"]].view(-1) < first_visual.repeat_interleave(gi["text_mask"].sum(1))).all())
    bias = model._cross_attention_bias(attn, model._gate_keep(gi, attn), torch.float32)
    assert torch.isinf(bias[~visual]).all() and torch.isfinite(bias[visual]).all()

    out = model(batch)
    for key in ("gate_loss", "loss_distill", "loss_gated", "loss_full", "keep_xsample_std"):
        assert key in out, key
    assert out["loss_distill"] > 0
    gate_params = list(model.eye_gate.parameters())
    vlm_params = [p for p in model.qwen_vl_interface.parameters() if p.requires_grad]
    out["gate_loss"].backward()  # gate path: reaches the gate, never the VLM / projectors
    assert all(p.grad is not None for p in gate_params)
    assert all(p.grad is None for p in vlm_params)
    assert all(p.grad is None for p in model.project_layers.parameters())
    gate_grads = [p.grad.clone() for p in gate_params]
    out["action_loss"].backward()  # full path: VLM + DiT, nothing on the gate
    assert any(p.grad is not None for p in vlm_params)
    assert all(torch.equal(p.grad, g) for p, g in zip(gate_params, gate_grads))

    model.eval()
    pred = model.predict_action([_sample(rng)])
    assert np.all(np.isfinite(pred["normalized_actions"]))


def test_gate_position_centering(tiny_qwen_drive_dir):
    """h_p − μ_p removes what every sample shares at a position; the model runs with it."""
    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.framework.VLM4A.QwenDrivePI import ViewGate

    gate = ViewGate(8, 16, 0.2, position_slots=32).train()
    torch.manual_seed(0)
    pattern = torch.randn(1, 10, 8) * 50  # position-only component (e.g. rows / sequence position)
    content = torch.randn(4, 10, 8)
    out = gate.center_positions(pattern + content)  # first update: μ = batch mean
    assert torch.allclose(out, content - content.mean(0, keepdim=True), atol=1e-4)
    with pytest.raises(ValueError):
        gate.center_positions(torch.randn(4, 11, 8))  # the token grid must stay fixed

    path, _ = tiny_qwen_drive_dir
    cfg = {"enabled": True, "mode": "learned", "parameterization": "budgeted", "budget_loss_weight": 0.0,
           "gated_loss": "distill", "gated_grad": "gate", "position_center": True, "position_slots": 256}
    model = build_framework(_make_cfg(str(path), cfg, drive={"text_first": True, "dit_visual_only": True})).float()
    rng = np.random.default_rng(0)
    out = model([_sample(rng), _sample(rng)])
    assert bool(model.eye_gate.pos_initialized) and int(model.eye_gate.pos_count) > 0
    out["gate_loss"].backward()
    assert all(p.grad is not None for p in model.eye_gate.parameters())


def test_textdrop_scheme_target_query(tiny_qwen_drive_dir):
    """textdrop: gate (target-point query) trained only by the text-dropped distillation; VLM + DiT by the gated
    all-token flow loss, with the gate fixed there."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    gate = {"enabled": True, "mode": "learned", "parameterization": "budgeted", "budget_loss_weight": 0.0,
            "query": "target", "scheme": "textdrop"}
    model = build_framework(_make_cfg(str(path), gate)).float()
    rng = np.random.default_rng(0)
    batch = [_sample(rng), _sample(rng)]
    for b, xy in zip(batch, ([20.0, 5.0], [24.0, -3.0])):
        b["meta"] = {"target_xy": np.array(xy, np.float32)}
    out = model(batch)
    for key in ("gate_loss", "loss_distill", "loss_teacher", "loss_gated"):
        assert key in out, key
    gate_params = list(model.eye_gate.parameters())
    vlm_params = [p for p in model.qwen_vl_interface.parameters() if p.requires_grad]
    out["gate_loss"].backward()
    assert all(p.grad is not None for p in model.eye_gate.target_embed.parameters())
    assert all(p.grad is None for p in vlm_params)
    gate_grads = [None if p.grad is None else p.grad.clone() for p in gate_params]
    out["action_loss"].backward()
    assert any(p.grad is not None for p in vlm_params)
    assert all((g is None and p.grad is None) or torch.equal(p.grad, g) for p, g in zip(gate_params, gate_grads))

    # eval outputs: gate scores, DiT attention of the inference path and of the text-dropped path
    model.eval()
    pred = model.predict_action([_sample(rng) | {"meta": {"target_xy": np.array([20.0, 0.0], np.float32)}}])
    for key in ("score_maps", "attn_maps", "attn_maps_textdrop", "attn_text_mass", "attn_text_mass_textdrop",
                "normalized_actions_textdrop"):
        assert key in pred, key
    assert pred["attn_text_mass_textdrop"][0] < 1e-6 < pred["attn_text_mass"][0] < 1.0
    vis_attn = sum(float(m.sum()) for m in pred["attn_maps"][0])
    assert abs(vis_attn + pred["attn_text_mass"][0] - 1.0) < 1e-3  # attention sums to 1 over the tokens
    assert abs(sum(float(m.sum()) for m in pred["attn_maps_textdrop"][0]) - 1.0) < 1e-3

    # the mask depends on the target point
    sample = _sample(rng)
    maps = []
    for xy in ([20.0, 10.0], [20.0, -10.0]):
        sample["meta"] = {"target_xy": np.array(xy, np.float32)}
        maps.append(model.predict_action([sample])["keep_maps"][0][1])
    assert not np.allclose(maps[0], maps[1])


def test_gate_signal_measure(tiny_qwen_drive_dir):
    """examples/drive/PAI-AV/gate_signal.py: losses of learned / random / uniform / oracle masks on one sample."""
    import sys
    from pathlib import Path

    from starVLA.model.framework.base_framework import build_framework

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "drive" / "PAI-AV"))
    from gate_signal import measure

    path, _ = tiny_qwen_drive_dir
    gate = {"enabled": True, "mode": "learned", "parameterization": "budgeted", "budget_loss_weight": 0.0,
            "query": "target", "scheme": "textdrop"}
    model = build_framework(_make_cfg(str(path), gate)).float().eval().requires_grad_(False)
    ex = _sample(np.random.default_rng(0)) | {"meta": {"target_xy": np.array([20.0, 3.0], np.float32)}}
    res, learned, oracle, gl = measure(model, ex, draws=2, permutations=2, oracle_steps=5, oracle_lr=0.3)
    for k in ("learned", "random", "uniform", "oracle", "adv_learned", "adv_oracle"):
        assert np.isfinite(res[k]), k
    assert learned.shape == oracle.shape
    for v in gl.frames.unique():  # same mask family: mean keep = budget per frame
        assert abs(float(oracle[gl.frames == v].mean()) - gl.budget) < 1e-3


def test_visual_keep_blocks_token(tiny_qwen_drive_dir):
    """keep 1 = unmodified language model; keep 0 on token p: nothing of p reaches any other token (softmax attention
    and Gated DeltaNet layers), i.e. the other tokens' outputs do not depend on p's embedding."""
    from starVLA.model.modules.vlm.visual_keep import attach

    _, ref = tiny_qwen_drive_dir
    lm = ref.model.language_model.float().eval()
    attach(lm)
    torch.manual_seed(0)
    length, p = 12, 5
    emb = torch.randn(1, length, lm.config.hidden_size)
    other = emb.clone()
    other[0, p] = torch.randn(lm.config.hidden_size) * 3
    pos = torch.arange(length)[None]
    keep = torch.ones(1, length)
    keep[0, p] = 0.0
    idx = [i for i in range(length) if i != p]
    with torch.no_grad():
        base = lm(inputs_embeds=emb, position_ids=pos).last_hidden_state
        ones = lm(inputs_embeds=emb, position_ids=pos, visual_keep=torch.ones(1, length)).last_hidden_state
        a = lm(inputs_embeds=emb, position_ids=pos, visual_keep=keep).last_hidden_state
        b = lm(inputs_embeds=other, position_ids=pos, visual_keep=keep).last_hidden_state
        c = lm(inputs_embeds=other, position_ids=pos).last_hidden_state
        half = keep.clone()
        half[0, p] = 0.5
        d = lm(inputs_embeds=other, position_ids=pos, visual_keep=half).last_hidden_state
    assert torch.allclose(ones, base, atol=1e-4)
    assert torch.allclose(a[:, idx], b[:, idx], atol=1e-4)  # p's content does not reach the others
    assert not torch.allclose(base[:, idx], c[:, idx], atol=1e-3)  # without the mask it does
    gap = lambda x: float((x[:, idx] - b[:, idx]).abs().mean())  # noqa: E731
    assert 0 < gap(d) < gap(c)  # a soft keep weight lets part of it through


def test_visual_keep_gradient_checkpointing(tiny_qwen_drive_dir):
    """The keep weights travel as a layer kwarg, so checkpoint recomputation sees the same weights."""
    import copy

    from starVLA.model.modules.vlm.visual_keep import attach

    _, ref = tiny_qwen_drive_dir
    grads = []
    for ckpt in (False, True):
        model = copy.deepcopy(ref).float().train()
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm = model.model.language_model
        attach(lm)
        torch.manual_seed(0)
        emb = torch.randn(1, 10, lm.config.hidden_size)
        keep = torch.rand(1, 10).clamp(0.05, 1).requires_grad_(True)
        lm(inputs_embeds=emb, position_ids=torch.arange(10)[None], visual_keep=keep).last_hidden_state.sum().backward()
        grads.append(keep.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-4)


def test_vlm_keep_scheme(tiny_qwen_drive_dir):
    """scheme vlm_keep: three paths, the gate (pre-LLM image embeddings + target / speed) gets gradients."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    gate = {"enabled": True, "mode": "learned", "parameterization": "budgeted", "budget_loss_weight": 0.0,
            "query": "target_speed", "scheme": "vlm_keep", "removal_warmup_steps": 0}
    model = build_framework(_make_cfg(str(path), gate)).float()
    rng = np.random.default_rng(0)
    batch = [_sample(rng) | {"meta": {"target_xy": np.array(xy, np.float32), "v0": v}}
             for xy, v in (([20.0, 4.0], 5.0), ([22.0, -6.0], 9.0))]
    out = model(batch)
    for key in ("loss_full", "loss_gated", "loss_removed", "removed_frac", "keep_view1"):
        assert key in out and torch.isfinite(out[key]).all(), key
    assert 0.2 < float(out["removed_frac"]) < 0.9
    out["action_loss"].backward()
    assert all(p.grad is not None for p in model.eye_gate.parameters() if p.requires_grad)
    model.eval()
    pred = model.predict_action([batch[0]])
    assert np.all(np.isfinite(pred["normalized_actions"])) and "removed_maps" in pred


def test_gate_input_standardization():
    """A shared near-constant massive channel makes the plain gate input-independent; standardising fixes it."""
    from starVLA.model.framework.VLM4A.QwenDrivePI import ViewGate

    torch.manual_seed(0)
    width = 64

    def tokens(n):
        x = torch.randn(n, width)
        x[:, 0] = 45.0 + 0.1 * torch.randn(n)  # massive, near-constant channel shared by visual and text tokens
        return x

    h, text = tokens(200), tokens(20)
    spread = {}
    for standardize in (False, True):
        torch.manual_seed(1)
        gate = ViewGate(width, 32, init_keep=0.5, standardize=standardize).train()
        logits = gate(h, text)
        spread[standardize] = (logits.std() / logits.abs().mean()).item()
    assert spread[True] > 5 * spread[False], spread

    # running statistics: initialised from the first batch, then an EMA; used unchanged in eval
    gate = ViewGate(width, 32, init_keep=0.5).train()
    gate(h, text)
    assert bool(gate.std_h.initialized) and torch.allclose(gate.std_h.mean, h.mean(0), atol=1e-5)
    mean_before = gate.std_h.mean.clone()
    gate.eval()
    gate(tokens(50), text)
    assert torch.equal(gate.std_h.mean, mean_before)


def test_budgeted_keep():
    """Budget and contrast fixed by construction: exact mean, invariant to the score scale, soft, differentiable."""
    from starVLA.model.framework.VLM4A.QwenDrivePI import budgeted_keep

    torch.manual_seed(0)
    s = torch.randn(900, requires_grad=True)
    m = budgeted_keep(s, 0.2, 2.0)
    assert abs(m.mean().item() - 0.2) < 1e-4
    # scaling the scores (what saturates a plain sigmoid gate) does not change the mask
    assert torch.allclose(budgeted_keep(100 * s.detach(), 0.2, 2.0), m.detach(), atol=1e-5)
    # soft: the bulk of the tokens (|z| <= 2) stays away from 0/1; only the far tails approach it
    assert ((m > 0.005) & (m < 0.995)).float().mean().item() > 0.9
    (m * torch.randn(900)).sum().backward()
    assert (s.grad != 0).all()


def test_budgeted_keep_gradient_matches_finite_differences():
    """The bisection is not differentiated; the implicit-function term must make the gradient exact."""
    from starVLA.model.framework.VLM4A.QwenDrivePI import budgeted_keep

    torch.manual_seed(0)
    s = torch.randn(50, dtype=torch.float64, requires_grad=True)
    c = torch.randn(50, dtype=torch.float64)
    loss = lambda x: (budgeted_keep(x, 0.2, 2.0, iters=200) * c).sum()  # noqa: E731
    loss(s).backward()
    eps, num = 1e-6, torch.zeros(50, dtype=torch.float64)
    with torch.no_grad():
        for i in range(50):
            d = torch.zeros(50, dtype=torch.float64)
            d[i] = eps
            num[i] = (loss(s + d) - loss(s - d)) / (2 * eps)
    assert torch.allclose(s.grad, num, rtol=1e-4, atol=1e-7), (s.grad - num).abs().max()


def test_eye_gate_budgeted(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    cfg = {"enabled": True, "mode": "learned", "parameterization": "budgeted", "contrast": 2.0, "budget_loss_weight": 0.0}
    model = build_framework(_make_cfg(str(path), cfg)).float()
    rng = np.random.default_rng(0)
    out = model([_sample(rng), _sample(rng)])
    assert "loss_budget" not in out
    assert abs(out["keep_view0"].item() - 0.2) < 1e-3 and abs(out["keep_view1"].item() - 0.2) < 1e-3
    out["action_loss"].backward()
    assert model.eye_gate.fc1.weight.grad.abs().sum() > 0


def test_drive_prompt():
    from starVLA.dataloader.pai_av_drive import drive_prompt

    assert drive_prompt("predict trajectory", np.array([24.71, -3.94]), 8.26) == (
        "predict trajectory. speed: 8.3 m/s. target point: x 24.7 m, y -3.9 m"
    )
    assert drive_prompt("predict trajectory") == "predict trajectory"


def test_unicycle_round_trip_and_normalizer():
    """accel / curvature encoding of a smooth turn decodes back to the same positions; mean/std normaliser."""
    from starVLA.dataloader.pai_av_drive import Normalizer
    from starVLA.model.modules.action_space.unicycle import UnicycleCodec

    t = np.arange(1, 26) * 0.1
    v0, kappa = 8.0, 0.05  # constant speed on a 20 m radius arc
    yaw = kappa * v0 * t
    xy = np.stack([np.sin(yaw) / kappa, (1 - np.cos(yaw)) / kappa], -1)
    codec = UnicycleCodec(25)
    controls = codec.encode(xy, yaw, v0)
    assert np.allclose(controls[5:-5, 1], kappa, atol=2e-3) and np.allclose(controls[5:-5, 0], 0.0, atol=0.05)
    assert np.abs(codec.decode(controls[None], [v0])[0].numpy() - xy).max() < 0.05

    norm = Normalizer({"action": {"norm": "mean_std", "mean": [0.0, 0.0], "std": [1.0, 0.02]}})
    z = norm.normalize("action", controls)
    assert np.allclose(norm.unnormalize("action", z), controls, atol=1e-5)


@pytest.fixture(scope="module")
def tiny_anchors(tmp_path_factory):
    rng = np.random.default_rng(0)
    steps = np.arange(10)[:, None] * 0.1
    anchors = np.stack([np.concatenate([v * steps, c * (v * steps) ** 2], 1) for v in (2, 8, 15) for c in (-0.05, 0, 0.05)])
    path = tmp_path_factory.mktemp("anchors") / "anchors.npz"
    np.savez(path, anchors=anchors.astype(np.float32) + rng.normal(0, 0.01, anchors.shape).astype(np.float32),
             residual_std=np.full((10, 2), 0.3, np.float32),
             action_q01=np.array([0.0, -1.0], np.float32), action_q99=np.array([15.0, 1.0], np.float32))
    return str(path)


def _anchor_cfg(path, **kw):
    cfg = {"enabled": True, "path": path, "stage": 2, "reference_top_n": 3, "target_top_n": 3}
    cfg.update(kw)
    return cfg


def test_anchor_stage1(tiny_qwen_drive_dir, tiny_anchors):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    model = build_framework(_make_cfg(str(path), anchor=_anchor_cfg(tiny_anchors, stage=1))).float()
    rng = np.random.default_rng(0)
    out = model([_sample(rng), _sample(rng)])
    assert {"loss_anchor_cls", "anchor_top1_acc", "anchor_topn_recall"} <= set(out) and "loss_flow" not in out
    out["action_loss"].backward()
    assert model.anchor_query.grad is not None and model.anchor_classifier[-1].weight.grad is not None
    assert all(p.grad is None for p in model.action_model.parameters())
    model.eval()
    pred = model.predict_action([_sample(rng)])
    # stage 1 predicts the reference itself
    ref = pred["anchor_reference"][0]
    norm = 2 * (ref - np.array([0.0, -1.0])) / np.array([15.0, 2.0]) - 1
    assert np.allclose(pred["normalized_actions"][0], norm, atol=1e-5)  # no clamp (action_clip off)


@pytest.mark.parametrize("reference", ["soft", "hard"])
def test_anchor_stage2_gradient_to_logits(tiny_qwen_drive_dir, tiny_anchors, reference):
    """With the classification loss off, only the soft reference passes the flow loss gradient to the logits."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    cfg = _make_cfg(str(path), anchor=_anchor_cfg(tiny_anchors, reference=reference, cls_loss_weight=0.0))
    model = build_framework(cfg).float()
    rng = np.random.default_rng(0)
    out = model([_sample(rng), _sample(rng)])
    assert "loss_flow" in out and "anchor_weight_entropy" in out
    out["action_loss"].backward()
    grad = model.anchor_classifier[-1].weight.grad
    if reference == "soft":
        assert grad is not None and grad.abs().sum() > 0
    else:
        assert grad is None or grad.abs().sum() == 0
    assert model.anchor_embed[0].weight.grad is not None
    model.eval()
    pred = model.predict_action([_sample(rng)])
    assert pred["normalized_actions"].shape == (1, 10, 2) and pred["anchor_ids"].shape[1] == (3 if reference == "soft" else 1)


def test_anchor_with_eye_gate(tiny_qwen_drive_dir, tiny_anchors):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    cfg = _make_cfg(str(path), eye_gate={"enabled": True, "mode": "learned"}, anchor=_anchor_cfg(tiny_anchors))
    model = build_framework(cfg).float()
    rng = np.random.default_rng(0)
    out = model([_sample(rng), _sample(rng)])
    assert {"loss_anchor_cls", "loss_gated", "loss_full", "loss_budget"} <= set(out)
    out["action_loss"].backward()
    assert all(p.grad is not None for p in model.eye_gate.parameters())
    model.eval()
    pred = model.predict_action([_sample(rng)])
    assert "keep_maps" in pred and "anchor_reference" in pred


@pytest.fixture(scope="module")
def tiny_control_anchors(tmp_path_factory):
    rng = np.random.default_rng(0)
    anchors = np.stack([np.stack([np.full(10, a), np.full(10, k)], -1) for a in (-1.0, 0.0, 1.0) for k in (-0.05, 0.0, 0.05)])
    path = tmp_path_factory.mktemp("canchors") / "anchors.npz"
    np.savez(path, anchors=anchors.astype(np.float32) + rng.normal(0, 0.001, anchors.shape).astype(np.float32),
             residual_std=np.full((10, 2), 0.1, np.float32), space="control", dt=np.float32(0.1),
             action_mean=np.array([0.0, 0.0], np.float32), action_std=np.array([0.9, 0.025], np.float32))
    return str(path)


def test_anchor_control_space(tiny_qwen_drive_dir, tiny_control_anchors):
    """Control-space anchors: soft targets from metre distances after integrating from v0; stage 2 residual in
    control space; eval gets per-sample anchor trajectories."""
    from starVLA.model.framework.base_framework import build_framework
    from starVLA.model.modules.action_space.unicycle import unicycle_rollout

    path, _ = tiny_qwen_drive_dir
    for stage in (1, 2):
        model = build_framework(_make_cfg(str(path), anchor=_anchor_cfg(tiny_control_anchors, stage=stage))).float()
        assert model.anchor_space == "control"
        rng = np.random.default_rng(0)
        batch = [dict(_sample(rng), v0=float(v)) for v in (3.0, 12.0)]
        out = model(batch)
        assert torch.isfinite(out["action_loss"]) and ("loss_flow" in out) == (stage == 2)
        out["action_loss"].backward()
        assert model.anchor_classifier[-1].weight.grad is not None
        model.eval()
        pred = model.predict_action([batch[1]])
        assert pred["anchor_xy"].shape == (1, 9, 11, 2) and pred["anchor_reference"].shape == (1, 11, 2)
        if stage == 1:  # prediction = reference controls; its rollout from v0 is the reported reference trajectory
            ctl = pred["normalized_actions"][0] * np.array([0.9, 0.025])
            xy = unicycle_rollout(torch.as_tensor(ctl, dtype=torch.float64), torch.tensor(12.0, dtype=torch.float64))
            assert np.allclose(xy.numpy(), pred["anchor_reference"][0, 1:], atol=1e-3)

    # nearest anchor in metres depends on the speed: same controls, different v0 -> distances scale with speed
    d_slow = model._anchor_distances(model.anchors[:1], torch.tensor([2.0]))
    d_fast = model._anchor_distances(model.anchors[:1], torch.tensor([20.0]))
    assert d_fast[0, 2] > d_slow[0, 2]


# ──────────────────────────────────────────────────────────────────────
#  Lead-object / TTC readout (framework.ttc)
# ──────────────────────────────────────────────────────────────────────
def _three_path_cfg(base_vlm: str, ttc: dict = None, **extra):
    cfg = _make_cfg(
        base_vlm,
        eye_gate={"enabled": True, "mode": "learned", "scheme": "three_path", "parameterization": "budgeted",
                  "budget": 0.2, "budget_loss_weight": 0.0, "init_keep": 0.99, "query": "target_state"},
        drive={"target_flag": True, "target_dropout": 0.5, "history_flag": True, "history_dropout": 0.5},
    )
    cfg = OmegaConf.merge(cfg, {
        "framework": {"action_model": {"state_dim": 9, "state_horizon": 5}, "ttc": ttc or {"enabled": False}},
        "datasets": {"vla_data": {"state_mode": "traj", "state_target_point": True}},
    }, extra)
    return cfg


def _traj_sample(rng, lead=None):
    frames = [Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)) for _ in range(2)]
    meta = {"target_xy": rng.uniform(-20, 20, 2).astype(np.float32)}
    if lead is not None:
        meta["lead"] = np.asarray(lead, dtype=np.float32)
    return {
        "image": frames,
        "state": rng.uniform(-1, 1, (5, 7)).astype(np.float32),
        "action": rng.uniform(-1, 1, (10, 2)).astype(np.float32),
        "meta": meta,
    }


def _synthetic_track(speed=10.0, duration_s=12.0):
    import pandas as pd
    from scipy.spatial.transform import Rotation

    from starVLA.dataloader.pai_av_drive import EgoTrack

    t = np.arange(0, duration_s, 0.01)
    df = pd.DataFrame({
        "timestamp": (t * 1e6).astype(np.int64), "x": speed * t, "y": np.zeros_like(t), "z": np.zeros_like(t),
        "vx": np.full_like(t, speed), "vy": np.zeros_like(t), "vz": np.zeros_like(t),
        "ax": np.zeros_like(t), "ay": np.zeros_like(t), "az": np.zeros_like(t),
    })
    q = Rotation.from_euler("z", np.zeros((len(t), 1))).as_quat()
    df["qx"], df["qy"], df["qz"], df["qw"] = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return EgoTrack(df)


def test_lead_object_on_straight_road():
    import pandas as pd

    from starVLA.dataloader.pai_av_drive import lead_object

    track = _synthetic_track(speed=10.0)
    rows = []
    for ts in np.arange(0, 12, 0.1):  # obstacle boxes in the rig frame at their own timestamp
        ego_x = 10.0 * ts
        lead_x = 30.0 + 4.0 * ts  # 30 m ahead at t = 0, driving at 4 m/s -> closing 6 m/s
        rows.append([ts * 1e6, "lead", "automobile", lead_x - ego_x, 0.2, 4.6, 1.9])
        rows.append([ts * 1e6, "side", "automobile", 12.0, 3.6, 4.6, 1.9])  # next lane, parked relative to nothing
    obs = pd.DataFrame(rows, columns=["timestamp_us", "track_id", "label_class", "center_x", "center_y", "size_x",
                                      "size_y"])
    t0 = 2.0e6
    valid, has, gap, closing, inv = lead_object(obs, track, t0)
    expected_gap = (30.0 - 6.0 * 2.0) - 2.3 - 3.9
    assert valid == 1 and has == 1
    assert abs(gap - expected_gap) < 0.6
    assert abs(closing - 6.0) < 0.3
    assert abs(inv - 6.0 / expected_gap) < 0.05
    # nothing in the corridor -> has_lead 0; outside the labelled span -> valid 0
    side_only = obs[obs.track_id == "side"]
    assert lead_object(side_only, track, t0)[:2].tolist() == [1.0, 0.0]
    assert lead_object(obs, track, 30.0e6)[0] == 0.0
    assert lead_object(None, track, t0)[0] == 0.0


def test_ttc_three_path(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    torch.manual_seed(0)
    model = build_framework(_three_path_cfg(str(path), ttc={"enabled": True, "loss_weight": 1.0})).float()
    rng = np.random.default_rng(0)
    batch = [_traj_sample(rng, [1, 1, 20.0, 5.0, 0.25]), _traj_sample(rng, [1, 0, 80.0, 0.0, 0.0]),
             _traj_sample(rng)]  # the last one without labels
    out = model(batch)
    for key in ("ttc_A_inv_ttc", "ttc_B_inv_ttc", "ttc_C_inv_ttc"):
        assert torch.isfinite(out[key]), key
    # path C's TTC term is in gate_loss: it reaches the gate and the head, and (through the frozen expert) the DiT
    out["gate_loss"].backward(retain_graph=True)
    gate_grads = [p.grad for p in model.eye_gate.parameters() if p.grad is not None]
    assert gate_grads and any(g.abs().sum() > 0 for g in gate_grads)
    model.zero_grad(set_to_none=True)
    out["action_loss"].backward()
    assert all(p.grad is not None for p in model.ttc_head.parameters())
    model.eval()
    pred = model.predict_action([_traj_sample(rng)])
    assert pred["lead_pred"].shape == (1, 4) and np.all(np.isfinite(pred["lead_pred"]))
    assert pred["normalized_actions"].shape == (1, 10, 2)


def test_ttc_ungated(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    cfg = _three_path_cfg(str(path), ttc={"enabled": True})
    cfg.framework.eye_gate.enabled = False
    cfg.framework.eye_gate.scheme = "standard"
    model = build_framework(cfg).float()
    rng = np.random.default_rng(1)
    out = model([_traj_sample(rng, [1, 1, 10.0, 2.0, 0.2]), _traj_sample(rng, [1, 0, 80.0, 0.0, 0.0])])
    assert torch.isfinite(out["ttc_inv_ttc"])
    out["action_loss"].backward()
    assert all(p.grad is not None for p in model.ttc_head.parameters())
    model.eval()
    assert model.predict_action([_traj_sample(rng)])["lead_pred"].shape == (1, 4)


# ──────────────────────────────────────────────────────────────────────
#  Drift Q-Learning (framework.driftq)
# ──────────────────────────────────────────────────────────────────────
def test_drift_loss_attraction_and_repulsion():
    from starVLA.model.framework.VLM4A.QwenDrivePI import drift_loss

    # one sample: pure attraction, the loss is the squared distance to the data action
    a = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    target = torch.tensor([[0.0, 0.0]])
    loss = drift_loss(a, target, temp=0.5)
    assert torch.allclose(loss, torch.tensor([5.0]))
    loss.sum().backward()
    assert torch.allclose(a.grad, 2 * a.detach())  # gradient of ‖a − sg(a⁺)‖² with a⁺ = data action
    # two identical samples at the data action: attraction 0, repulsion 0 (a_k − a_i = 0) -> loss 0
    b = torch.zeros(1, 2, 2)
    assert float(drift_loss(b, torch.zeros(1, 2), temp=0.5)) == 0.0
    # two samples at the data action but apart: repulsion pushes them further apart (target outside the pair)
    c = torch.tensor([[[-0.1, 0.0], [0.1, 0.0]]], requires_grad=True)
    drift_loss(c, torch.zeros(1, 2), temp=0.5).sum().backward()
    assert c.grad[0, 0, 0] > 0 and c.grad[0, 1, 0] < 0  # gradient descent moves sample 0 left and sample 1 right


def _driftq_cfg(base_vlm: str, gate: bool = True, **dq):
    cfg = _three_path_cfg(base_vlm)
    if not gate:
        cfg.framework.eye_gate.enabled = False
        cfg.framework.eye_gate.scheme = "standard"
    return OmegaConf.merge(cfg, {"framework": {
        "action_model": {"num_inference_timesteps": 1},
        "driftq": {"enabled": True, "num_samples": 3, "critic_hidden": 32, "critic_layers": 2, "q_warmup_steps": 0,
                   **dq},
    }})


def _transition(rng, done=0.0, with_next=True):
    ex = _traj_sample(rng)
    ex.update(target_xy=ex["meta"]["target_xy"], v0=5.0, history_present=1.0, reward=0.3, done=done,
              next=None)
    if with_next:
        nxt = _traj_sample(rng)
        nxt.update(target_xy=nxt["meta"]["target_xy"], v0=5.0, history_present=1.0)
        ex["next"] = nxt
    return ex


def _grads(module):
    return [p.grad for p in module.parameters() if p.requires_grad]


def test_driftq_gradient_routing(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    batch = [_transition(rng), _transition(rng, done=1.0, with_next=False), _transition(rng)]
    # L_Q alone (alpha 0, no critic loss): gradient to the actor (DiT) and the mask, none to the critics
    model = build_framework(_driftq_cfg(str(path), alpha=0.0, critic_loss_weight=0.0)).float()
    out = model(batch)
    out["action_loss"].backward()
    assert all(g is None or float(g.abs().sum()) == 0 for g in _grads(model.driftq_critic))
    assert any(g is not None and float(g.abs().sum()) > 0 for g in _grads(model.action_model))
    assert any(g is not None and float(g.abs().sum()) > 0 for g in _grads(model.eye_gate))
    assert all(p.grad is None for p in model.qwen_vl_interface.parameters())  # freeze_vlm
    # with the critic loss: the critics get gradients, the target critics none
    model.zero_grad(set_to_none=True)
    model.config.framework.driftq.critic_loss_weight = 1.0
    out = model(batch)
    out["action_loss"].backward()
    assert any(g is not None and float(g.abs().sum()) > 0 for g in _grads(model.driftq_critic))
    assert all(p.grad is None for p in model.driftq_target.parameters())
    for key in ("loss_critic", "loss_drift", "loss_q", "q_pi", "keep_view1"):
        assert torch.isfinite(out[key]), key
    # Polyak update moves the target critics toward the online ones
    before = [p.clone() for p in model.driftq_target.parameters()]
    with torch.no_grad():
        for p in model.driftq_critic.parameters():
            p.add_(1.0)
    model.driftq_update_target()
    moved = [float((p - q).abs().max()) for p, q in zip(model.driftq_target.parameters(), before)]
    assert min(moved) > 0.004 and max(moved) < 0.006
    # inference: one-step sample
    model.eval()
    pred = model.predict_action([_traj_sample(rng)])["normalized_actions"]
    assert pred.shape == (1, 10, 2) and np.all(np.isfinite(pred))


def test_driftq_ungated_and_drift_only(tiny_qwen_drive_dir):
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    model = build_framework(_driftq_cfg(str(path), gate=False, drift_on="expert")).float()
    batch = [_transition(rng), _transition(rng)]
    batch[0]["meta"]["source"] = "expert"
    out = model(batch)
    assert torch.isfinite(out["action_loss"])
    out["action_loss"].backward()
    assert "keep_view0" not in out


def test_driftq_transitions_from_records(tmp_path):
    import pandas as pd

    from starVLA.dataloader.driftq_transitions import SimTransitionDataset, build_transitions, write_jsonl

    rng = np.random.default_rng(0)
    session = "841ee812-f312-11f1-9dde-2178d48c8263"
    rec_dir = tmp_path / "records" / session
    rec_dir.mkdir(parents=True)
    import cv2

    jpg = cv2.imencode(".jpg", rng.integers(0, 255, (32, 48, 3), dtype=np.uint8))[1].tobytes()
    t_start = 1_000_000_000
    for k in range(6):  # plans every 0.5 s
        np.savez(rec_dir / f"{t_start + k * 500_000}.npz", frames=np.array([jpg, jpg], dtype=object),
                 state=np.zeros((5, 7), np.float32), target_xy=np.zeros(2, np.float32), v0=np.float32(5.0),
                 history_present=np.float32(1.0), action=np.zeros((10, 2), np.float32),
                 timestamp_us=np.int64(t_start + k * 500_000))
    # metrics: 10 Hz, progress linear over a 100 m route, front collision at 1.7 s
    ts = t_start + np.arange(0, 31) * 100_000
    rows = []
    for i, t in enumerate(ts):
        rows += [("progress", t, i / 100.0), ("gt_dist_traveled_m", t, 100.0),
                 ("collision_front", t, float(i >= 17)), ("offroad", t, 0.0)]
    mdir = tmp_path / "run" / "rollouts" / "clipgt-x" / session
    mdir.mkdir(parents=True)
    pd.DataFrame(rows, columns=["name", "timestamps_us", "values"]).to_parquet(mdir / "metrics.parquet")
    out, stats = build_transitions(str(tmp_path / "records"), [str(tmp_path / "run")])
    # plans at 0, 0.5, 1.0 continue; the plan at 1.5 s ends in the collision at 1.7 s; later plans dropped
    assert [r["done"] for r in out] == [0.0, 0.0, 0.0, 1.0]
    assert abs(out[0]["reward"] - 0.5) < 1e-6  # 5 % of 100 m = 5 m per 0.5 s, / 10 m
    assert out[-1]["reward"] < -4.0 and out[-1]["next"] is None
    write_jsonl(out, str(tmp_path / "t.jsonl"))
    item = SimTransitionDataset(str(tmp_path / "t.jsonl"))[0]
    assert item["next"] is not None and len(item["image"]) == 2 and item["reward"] > 0


def test_predict_with_driver_sampler_signature(tiny_qwen_drive_dir):
    """The closed-loop driver replaces predict_action by samplers with the original signature (no return_hidden)."""
    from starVLA.model.framework.base_framework import build_framework

    path, _ = tiny_qwen_drive_dir
    model = build_framework(_three_path_cfg(str(path))).float().eval()
    inner = model.action_model.predict_action

    def sampler(vl_embs_list, state=None, encoder_attention_mask=None, query_bias=None, noise=None):
        return inner(vl_embs_list, state, encoder_attention_mask=encoder_attention_mask, query_bias=query_bias, noise=noise)

    model.action_model.predict_action = sampler
    model.config.framework.eye_gate.eval_controls = False
    out = model.predict_action([_traj_sample(np.random.default_rng(0))])
    assert out["normalized_actions"].shape == (1, 10, 2)
