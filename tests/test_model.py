import copy

import torch

from cove import cca
from cove.config import COVEConfig, NYUD_TASKS
from cove.model import COVE

EXPERT = {"hidden_size": 32, "patch_size": 16, "image_mean": (0.5,) * 3, "image_std": (0.5,) * 3,
          "interp": "bilinear", "path": ""}


def tiny_config(**overrides):
    values = dict(
        dataset="NYUD", tasks=copy.deepcopy(NYUD_TASKS),
        experts={n: dict(EXPERT) for n in ("a", "b", "c")},
        image_size=64, token_grid=4, hidden_size=64, num_heads=4, ffn_dim=96, instruction_dim=16,
        aligner_hidden_size=64, composer_rank=32, composer_heads=4, composer_ffn_dim=48, routing_dim=32,
        query_pretrained=None, decoder_channels=(16, 16, 8), head_hidden_size=8, grad_checkpointing=False,
    )
    values.update(overrides)
    return COVEConfig(**values)


def inputs(config, batch=2):
    image = torch.rand(batch, 3, config.image_size, config.image_size)
    feats = {n: {b: torch.randn(batch, config.num_tokens, 32) for b in config.expert_blocks} for n in config.experts}
    instructions = torch.randn(len(config.tasks), config.instruction_dim)
    s = config.image_size
    labels = {
        "semantic_segmentation": torch.randint(0, 40, (batch, s, s)),
        "depth_estimation": torch.rand(batch, 1, s, s) * 5 + 1,
        "surface_normal": torch.nn.functional.normalize(torch.randn(batch, 3, s, s), dim=1),
        "boundary_detection": (torch.rand(batch, 1, s, s) > 0.9).float(),
    }
    return image, feats, instructions, labels


def test_forward_shapes_and_candidate_pool():
    torch.manual_seed(0)
    config = tiny_config()
    model = COVE(config).eval()
    image, feats, instructions, _ = inputs(config)
    out = model(image, feats, instructions)
    assert out["candidate_names"] == ["a", "b", "c", "a|b", "a|c", "b|c"]
    assert out["routing_weights"].shape == (2, 4, 4, 16, 6)
    torch.testing.assert_close(out["routing_weights"].sum(-1), torch.ones(2, 4, 4, 16))
    assert out["predictions"]["semantic_segmentation"].shape == (2, 40, 64, 64)
    assert out["predictions"]["depth_estimation"].shape == (2, 1, 64, 64)
    torch.testing.assert_close(out["predictions"]["surface_normal"].norm(dim=1), torch.ones(2, 64, 64))


def test_noise_only_in_training():
    torch.manual_seed(0)
    config = tiny_config()
    model = COVE(config)
    image, feats, instructions, _ = inputs(config)
    model.eval()
    a = model(image, feats, instructions, noise_sigma=1.0)["routing_weights"]
    b = model(image, feats, instructions, noise_sigma=0.0)["routing_weights"]
    torch.testing.assert_close(a, b)
    model.train()
    c = model(image, feats, instructions, noise_sigma=1.0)["routing_weights"]
    assert not torch.allclose(b, c)


def test_leave_one_out_decode_matches_removing_candidate():
    """Eq. (9) on cached weights equals routing with candidate k excluded from the softmax."""
    torch.manual_seed(0)
    config = tiny_config()
    model = COVE(config).eval()
    image, feats, instructions, _ = inputs(config)
    with torch.no_grad():
        candidates = model.candidates(feats)
        queries = model.query_encoder(image, instructions)
        logits, values = model.router.scores(queries, candidates, 3)
        k = 4
        masked = logits.clone()
        masked[..., k] = -torch.inf
        expected = model.decode(queries, masked.softmax(-1), values)
        got = model.decode(queries, cca.leave_one_out(logits.softmax(-1), k), values)
    for t in expected:
        torch.testing.assert_close(got[t], expected[t])


def test_cf_loss_trains_router_only_through_log_q():
    torch.manual_seed(0)
    config = tiny_config(cf_weight=0.5)
    model = COVE(config).train()
    image, feats, instructions, labels = inputs(config)
    out = model(image, feats, instructions, labels=labels, noise_sigma=1.0, compute_cf=True)
    assert "cf_loss" in out and out["cf_loss"] > 0
    assert out["cf_target_mean"].shape == (6,)
    torch.testing.assert_close(out["cf_target_mean"].sum(), torch.tensor(1.0))
    # L_cf alone reaches the routing logits (query encoder, router q/k, composer keys) but not the decoders.
    model.zero_grad()
    cf_only, _ = model.counterfactual_loss(*_routing_state(model, image, feats, instructions), labels)
    cf_only.backward()
    assert model.router.q_proj["semantic_segmentation"].weight.grad.abs().sum() > 0
    assert model.query_encoder.instruction_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.decoders.parameters())
    assert model.router.fc1.weight.grad is None


def _routing_state(model, image, feats, instructions):
    candidates = model.candidates(feats)
    queries = model.query_encoder(image, instructions)
    logits, values = model.router.scores(queries, candidates, 3)
    return queries, logits, values, (logits + torch.randn_like(logits)).softmax(-1)


def test_training_step_without_composer():
    torch.manual_seed(0)
    config = tiny_config(use_composer=False)
    model = COVE(config).train()
    image, feats, instructions, labels = inputs(config)
    out = model(image, feats, instructions, labels=labels, compute_cf=True)
    out["loss"].backward()
    assert out["candidate_names"] == ["a", "b", "c"]
    assert all(p.grad is not None for p in model.parameters())
