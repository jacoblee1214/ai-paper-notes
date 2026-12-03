"""minimal_impl.py 검증. 학습 없음: 무작위 로짓·작은 MLP의 순전파, autograd 기울기 값, 닫힌 식.
실행: python3 -m pytest analysis -q"""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import minimal_impl as M

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def logits(B=5, N=10, seed=0, scale=3.0, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(B, N, generator=g) + shift


# ----------------------------------------------------------- 식 (1)
def test_temperature_softmax_is_distribution_and_softens():
    z = logits()
    for T in (1, 2, 5, 20):
        q = M.softmax_T(z, T)
        assert torch.allclose(q.sum(-1), torch.ones(5))
    ent = [-(M.softmax_T(z, T) * M.log_softmax_T(z, T)).sum(-1).mean() for T in (1, 2, 5, 20)]
    assert all(a < b for a, b in zip(ent, ent[1:]))          # T가 크면 엔트로피 증가
    assert abs(ent[-1] - math.log(10)) < 0.05                # T -> 무한대는 균등 분포


def test_softmax_shift_invariant_and_argmax_preserved():
    z = logits()
    assert torch.allclose(M.softmax_T(z, 4), M.softmax_T(z + 7.3, 4))
    assert torch.equal(M.softmax_T(z, 7).argmax(-1), z.argmax(-1))


# ----------------------------------------------------------- 식 (2)
@pytest.mark.parametrize("T", [1.0, 2.0, 5.0, 20.0])
def test_eq2_autograd_matches_closed_form(T):
    zs, zt = logits(seed=1), logits(seed=2)
    assert torch.allclose(M.autograd_grad(zs, zt, T), M.grad_eq2(zs, zt, T), atol=1e-12)


def test_eq2_gradient_through_tiny_mlp_logits():
    """작은 MLP의 로짓에 retain_grad를 걸어 (q-p)/T와 비교(가중치 갱신 없음)."""
    x = logits(B=4, N=16, seed=3, scale=1.0)
    stu, tea = M.TinyMLP(16, 32, 10, seed=4), M.TinyMLP(16, 32, 10, seed=5, scale=3.0)
    zs = stu(x)
    zs.retain_grad()
    M.soft_ce(zs, tea(x).detach(), 4.0).sum().backward()
    assert torch.allclose(zs.grad, M.grad_eq2(zs.detach(), tea(x).detach(), 4.0), atol=1e-12)


def test_eq2_gradient_rows_sum_to_zero():
    zs, zt = logits(seed=1), logits(seed=2)
    assert M.grad_eq2(zs, zt, 3.0).sum(-1).abs().max() < 1e-12


# ----------------------------------------------------------- 식 (3)-(4)
def rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_eq3_error_shrinks_with_T_first_order():
    zs, zt = M.center(logits(seed=1)), M.center(logits(seed=2))
    errs = [rel_err(M.grad_eq3(zs, zt, T), M.grad_eq2(zs, zt, T)) for T in (10, 20, 40, 80, 160)]
    assert all(a > b for a, b in zip(errs, errs[1:]))
    ratios = [a / b for a, b in zip(errs, errs[1:])]
    assert all(1.8 < r < 2.2 for r in ratios)                # 상대 오차 ~ 1/T


def test_eq4_equals_eq3_when_zero_mean():
    zs, zt = M.center(logits(seed=1)), M.center(logits(seed=2))
    for T in (1.0, 5.0, 50.0):
        assert torch.allclose(M.grad_eq3(zs, zt, T), M.grad_eq4(zs, zt, T), atol=1e-14)


def test_eq4_relative_error_scales_as_one_over_T():
    zs, zt = M.center(logits(seed=1)), M.center(logits(seed=2))
    Ts = [10, 20, 40, 80, 160, 320]
    errs = [rel_err(M.grad_eq4(zs, zt, T), M.grad_eq2(zs, zt, T)) for T in Ts]
    slope = np.polyfit(np.log(Ts), np.log(errs), 1)[0]
    assert -1.1 < slope < -0.9
    assert errs[-1] < 0.05


def test_eq4_breaks_without_zero_mean_but_centered_form_holds():
    """평균이 다르면 식 (4)는 T를 키워도 오차가 남는다. 중심화(per-case 평균 제거)한 형태는 맞는다."""
    zs, zt = logits(seed=1, shift=0.0), logits(seed=2, shift=3.0)
    T = 200.0
    exact = M.grad_eq2(zs, zt, T)
    raw = M.grad_eq4(zs, zt, T)
    cen = M.grad_eq4(M.center(zs), M.center(zt), T)
    assert rel_err(cen, exact) < 0.05
    assert rel_err(raw, exact) > 0.3
    # 원 식의 오차는 T와 무관한 상수 (평균 차이만큼): T를 2배로 해도 그대로
    assert abs(rel_err(M.grad_eq4(zs, zt, 2 * T), M.grad_eq2(zs, zt, 2 * T)) - rel_err(raw, exact)) < 0.01


def test_distillation_gradient_is_shift_invariant_while_logit_mse_is_not():
    zs, zt = logits(seed=1), logits(seed=2)
    g0 = M.grad_eq2(zs, zt, 5.0)
    assert torch.allclose(g0, M.grad_eq2(zs, zt + 4.0, 5.0), atol=1e-14)
    assert torch.allclose(g0, M.grad_eq2(zs + 4.0, zt, 5.0), atol=1e-14)
    assert not torch.allclose(zs - zt, (zs + 4.0) - zt)      # 로짓 MSE의 기울기는 이동에 민감


# ----------------------------------------------------------- 2절: 1/T^2 와 T^2 배율
def test_soft_gradient_norm_scales_as_inverse_T_squared_only_at_high_T():
    zs, zt = M.center(logits(seed=1)), M.center(logits(seed=2))
    norm = lambda T: M.grad_eq2(zs, zt, T).norm().item()
    Ts = torch.tensor([20.0, 40.0, 80.0, 160.0], dtype=torch.float64)
    slope = np.polyfit(np.log(Ts.numpy()), np.log([norm(t) for t in Ts.tolist()]), 1)[0]
    assert -2.1 < slope < -1.9
    # 낮은 온도에서는 -2보다 완만하고, 온도가 오를수록 -2에 가까워진다
    local = [math.log(norm(2 * T) / norm(T)) / math.log(2.0) for T in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)]
    assert local[0] > -1.9
    assert abs(local[-1] + 2) < abs(local[0] + 2)


def test_T2_multiplier_keeps_soft_gradient_constant_at_high_T():
    zs, zt = M.center(logits(seed=1)), M.center(logits(seed=2))
    scaled = [(T * T * M.grad_eq2(zs, zt, T)).norm().item() for T in (20, 40, 80, 160)]
    assert max(scaled) / min(scaled) < 1.15
    limit = (zs - zt).norm().item() / zs.shape[-1]
    assert abs(scaled[-1] - limit) / limit < 0.05           # (1/N)(z - v)


def test_kd_loss_gradient_matches_T2_soft_plus_hard():
    zs, zt = logits(seed=1), logits(seed=2)
    y = torch.tensor([0, 3, 5, 7, 9])
    T, w = 4.0, 0.5
    z = zs.clone().requires_grad_(True)
    M.kd_loss(z, zt, y, T, w).backward()
    B = zs.shape[0]
    hard = (M.softmax_T(zs, 1.0) - F.one_hot(y, 10)) / B
    expect = T * T * M.grad_eq2(zs, zt, T) / B + w * hard
    assert torch.allclose(z.grad, expect, atol=1e-12)


# ----------------------------------------------------------- KL 대 교차 엔트로피, PyTorch 규약
def test_ce_equals_kl_plus_teacher_entropy_and_same_gradient():
    zs, zt = logits(seed=1), logits(seed=2)
    T = 3.0
    kl = F.kl_div(M.log_softmax_T(zs, T), M.softmax_T(zt, T), reduction="none").sum(-1)
    assert torch.allclose(M.soft_ce(zs, zt, T), kl + M.teacher_entropy(zt, T), atol=1e-12)
    z1, z2 = zs.clone().requires_grad_(True), zs.clone().requires_grad_(True)
    M.soft_ce(z1, zt, T).sum().backward()
    F.kl_div(M.log_softmax_T(z2, T), M.softmax_T(zt, T), reduction="sum").backward()
    assert torch.allclose(z1.grad, z2.grad, atol=1e-12)


def test_kl_div_reduction_conventions():
    zs, zt = logits(B=6, N=10, seed=1), logits(B=6, N=10, seed=2)
    lq, p = M.log_softmax_T(zs, 2.0), M.softmax_T(zt, 2.0)
    total = F.kl_div(lq, p, reduction="sum")
    assert torch.allclose(F.kl_div(lq, p, reduction="batchmean"), total / 6)
    with pytest.warns(UserWarning):
        mean = F.kl_div(lq, p, reduction="mean")
    assert torch.allclose(mean, total / 60)       # 원소 수로 나눔: 클래스 수만큼 작다


def test_kl_div_wrong_input_convention_is_not_equal():
    """입력에 확률을 넣으면(log 안 취함) 값이 달라진다: 흔한 실수."""
    zs, zt = logits(seed=1), logits(seed=2)
    good = F.kl_div(M.log_softmax_T(zs, 2.0), M.softmax_T(zt, 2.0), reduction="batchmean")
    bad = F.kl_div(M.softmax_T(zs, 2.0), M.softmax_T(zt, 2.0), reduction="batchmean")
    assert abs(good - bad) > 0.05


def test_kd_loss_kl_differs_from_ce_by_T2_teacher_entropy():
    zs, zt = logits(seed=1), logits(seed=2)
    y = torch.tensor([0, 3, 5, 7, 9])
    T = 4.0
    diff = M.kd_loss(zs, zt, y, T) - M.kd_loss_kl(zs, zt, y, T)
    assert torch.allclose(diff, T * T * M.teacher_entropy(zt, T).mean(), atol=1e-12)


def test_kd_loss_minimum_at_teacher_logits_up_to_shift():
    zt = logits(seed=2)
    y = torch.zeros(5, dtype=torch.long)
    T = 4.0
    at = M.kd_loss_kl(zt + 2.0, zt, y, T, hard_weight=0.0)
    assert at.abs() < 1e-12
    assert M.kd_loss_kl(logits(seed=9), zt, y, T, hard_weight=0.0) > 0.01


def test_temperature_must_be_applied_to_both_teacher_and_student():
    zs, zt = logits(seed=1), logits(seed=2)
    T = 5.0
    ok = M.soft_ce(zs, zt, T)
    wrong = -(M.softmax_T(zt, T) * M.log_softmax_T(zs, 1.0)).sum(-1)    # 학생에 T를 안 줌
    assert (ok - wrong).abs().max() > 0.1


# ----------------------------------------------------------- 5절: 전문가
def test_arithmetic_and_geometric_mean_minimize_eq5_variants():
    """KL(p, q)의 합은 산술평균에서, KL(q, p)의 합은 정규화한 기하평균에서 기울기가 0이다(5.4절 서술)."""
    ps = [M.softmax_T(logits(B=1, seed=s), 1.0)[0] for s in (1, 2, 3)]
    # q = softmax(z)로 매개화하고 z에서의 기울기를 본다
    am = M.arithmetic_mean(ps)
    z = torch.log(am).clone().requires_grad_(True)
    q = torch.softmax(z, -1)
    sum(((p * (p.log() - q.log())).sum()) for p in ps).backward()
    assert z.grad.abs().max() < 1e-12
    gm = M.geometric_mean(ps)
    z = torch.log(gm).clone().requires_grad_(True)
    q = torch.softmax(z, -1)
    sum(((q * (q.log() - p.log())).sum()) for p in ps).backward()
    assert z.grad.abs().max() < 1e-12


def test_specialist_kl_gradient_closed_form():
    """dustbin을 합친 KL의 로짓 기울기: special i는 q_i - p_i, dustbin 안의 j는 q_j (1 - p_dust/q_dust)."""
    N, S = 12, [1, 4, 7]
    z0 = logits(B=1, N=N, seed=1)[0]
    p_m = M.softmax_T(logits(B=1, N=len(S) + 1, seed=2)[0], 1.0)
    z = z0.clone().requires_grad_(True)
    M.specialist_kl(p_m, torch.log_softmax(z, -1), S).backward()
    q = torch.softmax(z0, -1)
    mask = torch.zeros(N, dtype=torch.bool); mask[S] = True
    q_dust = q[~mask].sum()
    expect = torch.zeros(N)
    expect[S] = q[S] - p_m[:-1]
    expect[~mask] = q[~mask] * (1 - p_m[-1] / q_dust)
    assert torch.allclose(z.grad, expect, atol=1e-12)


def test_specialist_matching_marginal_gives_zero_kl():
    N, S = 12, [1, 4, 7]
    logq = torch.log_softmax(logits(B=1, N=N, seed=1)[0], -1)
    p_m = torch.exp(M.merge_dustbin_logprob(logq, S))
    assert abs(p_m.sum() - 1) < 1e-12
    assert M.specialist_kl(p_m, logq, S).abs() < 1e-12


def test_dustbin_correction_recovers_true_posterior_under_oversampling():
    """특수 클래스가 비특수보다 r배 과표집된 분포에서 정확한 사후확률 p'를 만들고,
    dustbin 로짓에 log r을 더하면 원래 분포의 (special..., dustbin) 사후확률이 복원된다(5.2절)."""
    N, S, r = 12, [1, 4, 7], 6.0
    p = torch.softmax(logits(B=1, N=N, seed=1)[0], -1)
    mask = torch.zeros(N, dtype=torch.bool); mask[S] = True
    w = torch.where(mask, torch.tensor(r), torch.tensor(1.0))
    p_over = p * w / (p * w).sum()                         # 과표집된 학습 분포가 만드는 사후확률
    merged = torch.cat([p_over[S], p_over[~mask].sum()[None]])
    true_merged = torch.cat([p[S], p[~mask].sum()[None]])
    fixed = torch.softmax(M.dustbin_correct(torch.log(merged), r), -1)
    assert torch.allclose(fixed, true_merged, atol=1e-12)
    assert not torch.allclose(merged, true_merged, atol=1e-3)


def test_ensemble_objective_reduces_to_generalist_kl_without_specialists():
    N = 10
    z = logits(B=1, N=N, seed=1)[0]
    p_g = torch.softmax(logits(B=1, N=N, seed=2)[0], -1)
    logq = torch.log_softmax(z, -1)
    assert torch.allclose(M.ensemble_objective(p_g, [], logq), (p_g * (p_g.log() - logq)).sum())
