import math

import torch

from cove import cca


def test_noise_sigma_cosine_decay():
    assert cca.noise_sigma(1.0, 0, 100) == 1.0
    assert math.isclose(cca.noise_sigma(1.0, 50, 100), 0.5, abs_tol=1e-12)
    assert cca.noise_sigma(1.0, 100, 100) == 0.0
    assert cca.noise_sigma(1.0, 150, 100) == 0.0


def test_leave_one_out_renormalizes_remaining_weights():
    q = torch.softmax(torch.randn(2, 3, 5, 6), dim=-1)
    for k in range(6):
        r = cca.leave_one_out(q, k)
        assert torch.all(r[..., k] == 0)
        torch.testing.assert_close(r.sum(-1), torch.ones(2, 3, 5))
        others = [j for j in range(6) if j != k]
        torch.testing.assert_close(r[..., others], q[..., others] / q[..., others].sum(-1, keepdim=True))


def test_leave_one_out_matches_masked_softmax():
    z = torch.randn(4, 7, 6)
    q = z.softmax(-1)
    for k in range(6):
        masked = z.clone()
        masked[..., k] = -torch.inf
        torch.testing.assert_close(cca.leave_one_out(q, k), masked.softmax(-1))


def test_leave_one_out_clamps_denominator():
    q = torch.tensor([1.0, 0.0, 0.0])
    r = cca.leave_one_out(q, 0, eps=1e-6)
    assert torch.isfinite(r).all() and torch.all(r == 0)


def test_pool_to_tokens_is_masked_region_average():
    loss = torch.arange(16.0).view(1, 4, 4)
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    valid[0, 0, 0] = False                   # top-left token keeps 3 of 4 pixels
    valid[0, 2:, 2:] = False                 # bottom-right token has none
    pooled, token_valid = cca.pool_to_tokens(loss, valid, 2)
    torch.testing.assert_close(pooled[0, 0], torch.tensor((1 + 4 + 5) / 3))
    torch.testing.assert_close(pooled[0, 1], torch.tensor((2 + 3 + 6 + 7) / 4))
    assert token_valid.tolist() == [[True, True, True, False]]


def test_counterfactual_target_standardizes_gaps():
    gaps = torch.tensor([[1.0, 2.0, 4.0]])
    p = cca.counterfactual_target(gaps, kappa=0.5)
    std = gaps.std(-1, unbiased=False, keepdim=True)
    torch.testing.assert_close(p, torch.softmax(gaps / (0.5 * std + 1e-6), -1))
    # invariant to the loss scale (away from the eps regime)
    torch.testing.assert_close(cca.counterfactual_target(gaps * 100, 0.5), p, atol=1e-5, rtol=1e-4)
    # equal gaps -> uniform target
    torch.testing.assert_close(cca.counterfactual_target(torch.zeros(1, 4), 0.5), torch.full((1, 4), 0.25))


def test_counterfactual_loss_gradient_matches_paper():
    """d(-sum_k a_k log q~_k)/dz_j = A q~_j - a_j with detached a_k = [p_k - q~_k]_+."""
    z = torch.randn(1, 3, 6, requires_grad=True)
    p = torch.softmax(torch.randn(1, 3, 6), -1)
    valid = torch.tensor([[True, True, False]])
    q = z.softmax(-1)
    loss = cca.counterfactual_loss(q, p, valid)
    loss.backward()
    a = (p - q.detach()).clamp_min(0)
    expected = (a.sum(-1, keepdim=True) * q.detach() - a) / valid.sum()
    expected[0, 2] = 0
    torch.testing.assert_close(z.grad, expected)


def test_counterfactual_loss_vanishes_at_target():
    p = torch.softmax(torch.randn(2, 5, 6), -1)
    assert cca.counterfactual_loss(p, p, torch.ones(2, 5, dtype=torch.bool)).item() == 0.0
