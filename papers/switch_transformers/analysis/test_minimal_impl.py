"""minimal_impl.py 성질 시험. 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초)"""
import itertools
import math

import pytest
import torch

import minimal_impl as mi

torch.set_num_threads(1)


def rand_probs(G, T, N, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(scale * torch.randn(G, T, N, generator=g), dim=-1)


# ---- 용량과 버림 ------------------------------------------------------------------------


def test_expert_capacity_formula_and_rounding():
    assert mi.expert_capacity(512, 64, 1.0) == 8
    assert mi.expert_capacity(512, 64, 1.25) == 10
    assert mi.expert_capacity(100, 64, 1.0, "ceil") == 2 and mi.expert_capacity(100, 64, 1.0, "floor") == 1
    assert mi.expert_capacity(100, 64, 1.0, "round") == 2  # 1.5625 -> 2
    assert mi.expert_capacity(100, 64, 1.0, "floor", min_capacity=4) == 4  # Mesh TF: int() 내림과 최소 용량 4


@pytest.mark.parametrize("C", [1, 3, 8, 20])
def test_keep_counts_and_priority(C):
    probs = rand_probs(2, 128, 16, seed=C)
    r = mi.route_top1(probs, C)
    counts = torch.stack([torch.bincount(r["index"][g], minlength=16) for g in range(2)])  # 도착 수
    kept = torch.stack([torch.bincount(r["index"][g][r["keep"][g]], minlength=16) for g in range(2)])
    assert torch.equal(kept, counts.clamp(max=C))  # 전문가마다 min(도착 수, C)개만 남음
    # 버려지는 토큰은 도착 순서상 뒤쪽이다: 남은 토큰의 순번은 0..kept-1
    for g in range(2):
        for e in range(16):
            sel = (r["index"][g] == e) & r["keep"][g]
            assert sorted(r["position"][g][sel].tolist()) == list(range(int(kept[g, e])))
    assert torch.all(r["gate"][~r["keep"]] == 0)


def test_pseudocode_one_based_bug_keeps_capacity_minus_one():
    """부록 F 그림 15를 글자대로 옮기면(1 기반 순번 + less) 전문가마다 C-1개만 남는다."""
    probs = rand_probs(1, 256, 8, seed=3)
    C = 32
    ok = mi.route_top1(probs, C)
    bug = mi.route_top1(probs, C, one_based_bug=True)
    counts = torch.bincount(ok["index"][0], minlength=8)
    kept_ok = torch.bincount(ok["index"][0][ok["keep"][0]], minlength=8)
    kept_bug = torch.bincount(bug["index"][0][bug["keep"][0]], minlength=8)
    assert torch.equal(kept_ok, counts.clamp(max=C))
    assert torch.equal(kept_bug, counts.clamp(max=C - 1))
    assert (counts > C).any()  # 실제로 넘친 전문가가 있어야 시험이 의미 있음


def test_expected_drop_exact_by_enumeration():
    """T=6 토큰, N=3 전문가, 비균등 q: 3^6개 배정을 전부 세어 정확한 기댓값과 비교."""
    q, T, C = [0.5, 0.3, 0.2], 6, 2
    exact = 0.0
    for assign in itertools.product(range(3), repeat=T):
        p = math.prod(q[a] for a in assign)
        drop = sum(max(0, assign.count(e) - C) for e in range(3))
        exact += p * drop / T
    assert mi.expected_drop_fraction(T, q, C) == pytest.approx(exact, abs=1e-12)


def test_expected_drop_monotone_in_capacity_and_zero_when_large():
    T, N = 512, 64
    vals = [mi.expected_drop_fraction(T, [1 / N] * N, mi.expert_capacity(T, N, cf)) for cf in (1.0, 1.25, 1.5, 2.0, 3.0)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert mi.expected_drop_fraction(T, [1 / N] * N, T) == 0.0
    # 용량 1.0에서도 균등 무작위 배정이면 버림이 0이 아님: 균형이 잡혀도 분산 때문에 일부는 넘친다
    assert vals[0] > 0.05


def test_drop_fraction_falls_with_tokens_per_expert():
    """같은 용량 계수에서 전문가당 평균 토큰 m = T/N이 클수록 상대 변동이 줄어 버림이 줄어든다."""
    N = 16
    v = [mi.expected_drop_fraction(N * m, [1 / N] * N, round(1.25 * m)) for m in (8, 32, 128, 512)]
    assert all(a > b for a, b in zip(v, v[1:]))


# ---- 보조 손실 ----------------------------------------------------------------------------


def test_aux_loss_uniform_equals_alpha():
    N = 8
    probs = torch.full((1, N * 4, N), 1 / N)
    mask = torch.eye(N).repeat(4, 1).unsqueeze(0)  # 정확히 균등한 배정
    assert mi.load_balance_loss(probs, mask, alpha=0.01).item() == pytest.approx(0.01, rel=1e-6)
    assert mi.load_balance_loss(probs, mask, alpha=1.0).item() == pytest.approx(1.0, rel=1e-6)


def test_aux_loss_collapse_equals_N_when_confident():
    """모든 토큰이 한 전문가로 몰리고 그 확률이 1이면 N sum f P = N."""
    N, T = 8, 64
    probs = torch.zeros(1, T, N)
    probs[..., 3] = 1.0
    mask = probs.clone()
    assert mi.load_balance_loss(probs, mask).item() == pytest.approx(N)


def test_aux_loss_at_least_one_when_router_is_calibrated():
    """P = f (보정된 라우터)이면 N sum f^2 >= 1 이고 균등에서만 1 (코시-슈바르츠)."""
    N = 6
    for seed in range(5):
        g = torch.Generator().manual_seed(seed)
        f = torch.softmax(torch.randn(N, generator=g), 0)
        assert N * (f * f).sum() >= 1 - 1e-12
    f = torch.full((N,), 1 / N)
    assert N * (f * f).sum() == pytest.approx(1.0)


def test_aux_loss_can_go_below_one_with_adversarial_probs():
    """논문 2.2절의 '균등 분포에서 최소'는 f와 P가 함께 움직일 때의 직관이다. argmax와 모순되지 않는 (f, P) 중에는
    1보다 작은 것이 있다. N=2, f=(3/4, 1/4): 다수 토큰은 p=(.5,.5), 소수 토큰은 p=(0,1)."""
    T = 4
    probs = torch.tensor([[[0.5, 0.5]] * 3 + [[0.0, 1.0]]])  # 토큰 1-3은 전문가 0(동률의 낮은 인덱스), 토큰 4는 전문가 1
    r = mi.route_top1(probs, capacity=T)
    assert r["index"].tolist() == [[0, 0, 0, 1]]
    loss = mi.load_balance_loss(probs, r["mask"]).item()
    assert loss == pytest.approx(0.875)
    lo, k, h = mi.min_balance_loss_two_level(2)
    assert lo == pytest.approx(0.875, abs=1e-6) and k == 1 and h == pytest.approx(0.75, abs=1e-3)


def test_min_balance_loss_values_for_more_experts():
    """N이 커질수록 하한이 더 내려간다(이 가족에서의 탐색 값). 균등 배정의 값은 항상 1."""
    vals = [mi.min_balance_loss_two_level(N)[0] for N in (2, 4, 8, 64)]
    assert all(v < 1 for v in vals)
    assert all(a > b for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("G,T,N", [(1, 32, 4), (3, 40, 7)])
def test_aux_loss_gradient_closed_form(G, T, N):
    g = torch.Generator().manual_seed(G * 100 + N)
    logits = torch.randn(G, T, N, generator=g, dtype=torch.float64, requires_grad=True)
    probs = torch.softmax(logits, -1)
    mask = torch.nn.functional.one_hot(probs.argmax(-1), N).double()
    loss = mi.load_balance_loss(probs, mask, alpha=0.01)
    loss.backward()
    closed = mi.load_balance_grad_logits(probs.detach(), mask, alpha=0.01)
    assert torch.allclose(logits.grad, closed, atol=1e-14, rtol=1e-10)
    # 기울기의 토큰 합은 0이다(softmax는 로짓 상수 이동에 불변)
    assert torch.allclose(logits.grad.sum(-1), torch.zeros(G, T, dtype=torch.float64), atol=1e-14)


def test_aux_gradient_zero_when_f_uniform_even_if_P_is_not():
    """f가 균등이면 손실이 P에 무관한 상수(alpha)라서 P를 균등하게 만드는 신호가 없다."""
    N, T = 4, 16
    logits = (3 * torch.randn(1, T, N, generator=torch.Generator().manual_seed(1), dtype=torch.float64)).requires_grad_()
    probs = torch.softmax(logits, -1)
    mask = torch.eye(N, dtype=torch.float64).repeat(T // N, 1).unsqueeze(0)  # f 균등
    loss = mi.load_balance_loss(probs, mask)
    loss.backward()
    assert loss.item() == pytest.approx(1.0)
    assert logits.grad.abs().max().item() < 1e-14


def test_aux_gradient_pushes_overloaded_expert_down():
    N, T = 4, 40
    probs = torch.full((1, T, N), 1 / N, dtype=torch.float64)
    probs[..., 0] = 0.4
    probs[..., 1:] = 0.2
    idx = torch.tensor([0] * 25 + [1] * 5 + [2] * 5 + [3] * 5)
    mask = torch.nn.functional.one_hot(idx, N).double().unsqueeze(0)
    grad = mi.load_balance_grad_logits(probs, mask)
    assert (grad[..., 0] > 0).all()  # 과부하 전문가 0의 로짓은 내려가야(기울기 양수 = 경사하강에서 감소)
    assert (grad[..., 1:] < 0).all()


# ---- 층: 두 표현의 일치와 잔차 통과 ----------------------------------------------------------


@pytest.mark.parametrize("cf", [0.5, 1.0, 1.25, 2.0])
def test_loop_and_dispatch_combine_forms_agree(cf):
    layer = mi.SwitchFFN(32, 64, 8, capacity_factor=cf, seed=1)
    x = torch.randn(2, 40, 32, generator=torch.Generator().manual_seed(2))
    y1, info = layer(x)
    y2, r2 = layer.forward_einsum(x)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)
    assert torch.equal(info["keep"], r2["keep"])


def test_dropped_tokens_output_zero_so_residual_passes_input():
    layer = mi.SwitchFFN(32, 64, 4, capacity_factor=0.5, seed=3)  # 용량 절반: 반드시 버려짐
    x = torch.randn(1, 64, 32, generator=torch.Generator().manual_seed(4))
    y, info = layer(x)
    dropped = ~info["keep"][0]
    assert dropped.any() and info["dropped_frac"] == pytest.approx(0.5, abs=0.0) or info["dropped_frac"] >= 0.5
    assert torch.all(y[0][dropped] == 0)
    assert torch.equal((x + y)[0][dropped], x[0][dropped])  # 잔차 연결로 입력이 그대로 다음 층에 간다


def test_kept_token_output_is_gate_times_chosen_expert():
    layer = mi.SwitchFFN(16, 32, 4, capacity_factor=4.0, seed=5)  # 버림 없음
    x = torch.randn(1, 20, 16, generator=torch.Generator().manual_seed(6))
    y, info = layer(x)
    assert info["dropped_frac"] == 0.0
    for t in range(20):
        i = int(info["index"][0, t])
        expected = info["probs"][0, t, i] * layer.expert(i, x[0, t : t + 1])[0]
        assert torch.allclose(y[0, t], expected, atol=1e-6)


def test_router_gradient_nonzero_with_top1():
    """Shazeer 2017의 추측(k>1이어야 라우터 기울기가 있다)과 달리, top-1에서도 게이트 값 p_i(x)를 통해 기울기가 흐른다."""
    layer = mi.SwitchFFN(16, 32, 4, capacity_factor=4.0, seed=7)
    x = torch.randn(1, 24, 16, generator=torch.Generator().manual_seed(8))
    y, _ = layer(x)
    y.pow(2).sum().backward()
    assert layer.router_w.grad.abs().max().item() > 0


def test_capacity_is_per_group_not_global():
    """같은 토큰이라도 그룹으로 나누면 용량이 그룹마다 따로 적용되어 버림이 달라질 수 있다."""
    layer = mi.SwitchFFN(16, 32, 8, capacity_factor=1.0, seed=9)
    x = torch.randn(1, 256, 16, generator=torch.Generator().manual_seed(10))
    one_group = layer.route(x)["keep"].float().mean().item()
    many = layer.route(x.reshape(16, 16, 16))["keep"].float().mean().item()
    assert one_group != many


def test_init_scale_shrinks_router_logits():
    x = torch.randn(1, 128, 64, generator=torch.Generator().manual_seed(11))
    s = []
    for scale in (1.0, 0.1):
        layer = mi.SwitchFFN(64, 64, 16, init_scale=scale, seed=12)
        s.append(layer.route(x)["logits"].std().item())
    assert s[1] / s[0] == pytest.approx(math.sqrt(0.1), rel=0.02)


# ---- 선택적 정밀도 -----------------------------------------------------------------------------


def test_fp32_mode_matches_float64_reference():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 64, 128, generator=g)
    w = torch.randn(128, 16, generator=g) / math.sqrt(128)
    _, p32 = mi.router_logits_probs(x, w, "fp32")
    p64 = torch.softmax(x.double() @ w.double(), -1)
    assert (p32.double() - p64).abs().max().item() < 1e-5


def test_bf16_logits_create_ties_and_fp32_does_not():
    """bf16 가수는 8비트라 로짓이 커지면 격자가 성기다. 상위 두 로짓이 같은 bf16 값이 되는 토큰이 생긴다."""
    g = torch.Generator().manual_seed(0)
    T, N, d = 512, 64, 256
    x = torch.randn(1, T, d, generator=g)
    w = 16 * torch.randn(d, N, generator=g) / math.sqrt(d)  # 로짓 표준편차 약 16
    def tie_frac(mode):
        logits, _ = mi.router_logits_probs(x, w, mode)
        top2 = logits.topk(2, dim=-1).values
        return (top2[..., 0] == top2[..., 1]).float().mean().item()
    assert tie_frac("fp32") == 0.0
    assert tie_frac("bf16_matmul_fp32_softmax") > 0.0
    assert tie_frac("bf16_all") > 0.0


def test_bf16_probability_error_grows_with_logit_scale():
    g = torch.Generator().manual_seed(1)
    T, N, d = 512, 64, 256
    x = torch.randn(1, T, d, generator=g)
    w0 = torch.randn(d, N, generator=g) / math.sqrt(d)
    errs = []
    for s in (1.0, 8.0, 32.0):
        _, p32 = mi.router_logits_probs(x, s * w0, "fp32")
        _, pbf = mi.router_logits_probs(x, s * w0, "bf16_all")
        errs.append((pbf.float() - p32).abs().max().item())
    assert errs[0] < errs[1] < errs[2] or errs[2] > errs[0]
    assert errs[2] > 0.05


def test_jitter_is_multiplicative_on_inputs_and_deterministic_with_seed():
    x = torch.ones(1, 8, 4)
    w = torch.eye(4)[:, :4]
    l0, _ = mi.router_logits_probs(x, w, "fp32", 0.0)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    l1, _ = mi.router_logits_probs(x, w, "fp32", 0.1, g1)
    l2, _ = mi.router_logits_probs(x, w, "fp32", 0.1, g2)
    assert torch.equal(l1, l2) and not torch.equal(l0, l1)
    assert (l1 >= 0.9 - 1e-6).all() and (l1 <= 1.1 + 1e-6).all()  # 입력이 1이므로 로짓이 곧 U(0.9, 1.1)


# ---- 파라미터 수와 FLOPs (닫힌 식) ---------------------------------------------------------------


@pytest.mark.parametrize("spec,paper_b,tol", [
    (mi.T5_BASE, 0.223, 0.005), (mi.T5_XXL, 11.0, 0.01), (mi.SWITCH_BASE, 7.41, 0.005),
    (mi.SWITCH_XXL_128E, 395.0, 0.005), (mi.SWITCH_C, 1571.0, 0.002),
])
def test_param_counts_match_paper(spec, paper_b, tol):
    assert mi.total_params(spec) / 1e9 == pytest.approx(paper_b, rel=tol)


def test_table9_switch_xxl_needs_128_experts_not_64():
    """표 9는 Switch-XXL의 전문가 수를 64로 적지만 395B는 128개일 때 나온다. 64개면 약 201B."""
    assert mi.total_params(mi.SWITCH_XXL_64E) / 1e9 == pytest.approx(201.3, abs=0.2)
    assert mi.total_params(mi.SWITCH_XXL_128E) / 1e9 == pytest.approx(394.5, abs=0.2)


def test_table7_sparse_param_counts():
    counts = {e: mi.total_params(mi.Spec(768, 2048, 12, 64, 12, experts=e, freq=0.5)) / 1e9 for e in (16, 32, 64, 128, 256)}
    for e, paper in {16: 1.1, 32: 2.0, 64: 3.8, 128: 7.4, 256: 14.7}.items():
        assert counts[e] == pytest.approx(paper, rel=0.03)


def test_flop_matched_switch_base_router_overhead_small():
    base = mi.forward_flops_per_seq(mi.T5_BASE)
    sw = mi.forward_flops_per_seq(mi.SWITCH_BASE)
    assert 0 < sw / base - 1 < 0.01  # 라우터 FLOPs만 더해짐 (약 0.6%)
    assert mi.forward_flops_per_seq(mi.SWITCH_BASE, include_router=False) == base


def test_flops_reproduce_table9_within_convention_slack():
    for spec, paper in ((mi.T5_BASE, 124e9), (mi.T5_LARGE, 425e9), (mi.T5_XXL, 6.3e12)):
        assert mi.forward_flops_per_seq(spec) / paper == pytest.approx(1.0, abs=0.06)


def test_switch_c_has_more_params_and_fewer_flops_than_xxl():
    assert mi.total_params(mi.SWITCH_C) > 3.9 * mi.total_params(mi.SWITCH_XXL_128E)
    ratio = mi.forward_flops_per_seq(mi.SWITCH_XXL_128E) / mi.forward_flops_per_seq(mi.SWITCH_C)
    assert 6.0 < ratio < 8.5  # 본문의 '약 10배'보다 표 9의 값(6.3T/890B = 7.1)에 가깝다
