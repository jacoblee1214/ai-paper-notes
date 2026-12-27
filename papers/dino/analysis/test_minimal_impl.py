"""DINO 최소 구현의 성질 테스트. 학습 없음, 고정 시드 텐서, 갱신은 많아야 10스텝(EMA 산술)."""
import math

import pytest
import torch

import minimal_impl as M
from minimal_impl import DTYPE

K, B = 64, 32


def make_logits(sigma, seed=0):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(B, K, generator=g, dtype=DTYPE)
    mu = (torch.rand(K, generator=g, dtype=DTYPE) - 0.5) * 0.2
    mu[0] = 0.9
    return mu + sigma * noise


def stats(g, center, tau):
    p = M.teacher_probs(g, center, tau)
    h = M.entropy(p).mean().item()
    jsd = (M.entropy(p.mean(0)) - M.entropy(p).mean()).item()
    return h, jsd


ZERO = torch.zeros(1, K, dtype=DTYPE)


# ---------------------------------------------------------------- 식 (1), (5), 손실 하한
def test_student_probs_are_temperature_softmax():
    g = make_logits(0.1)
    p = M.student_probs(g, 0.1)
    assert torch.allclose(p.sum(-1), torch.ones(B, dtype=DTYPE))
    assert torch.allclose(p, torch.exp(g / 0.1) / torch.exp(g / 0.1).sum(-1, keepdim=True))


def test_cross_entropy_decomposition_eq5():
    t = M.teacher_probs(make_logits(0.2, 1), ZERO, 0.1)
    s = M.student_probs(make_logits(0.2, 2), 0.1)
    lhs = M.cross_entropy(t, torch.log(s))
    rhs = M.entropy(t) + M.kl(t, s)
    assert torch.allclose(lhs, rhs, atol=1e-12)


def test_loss_floor_is_teacher_entropy_when_student_matches():
    t = M.teacher_probs(make_logits(0.2, 1), ZERO, 0.1)
    assert torch.allclose(M.cross_entropy(t, torch.log(t)), M.entropy(t), atol=1e-12)
    assert M.kl(t, t).abs().max() < 1e-12


def test_loss_floor_zero_for_onehot_and_logK_for_uniform():
    onehot = torch.zeros(1, K, dtype=DTYPE)
    onehot[0, 3] = 1.0
    uniform = torch.full((1, K), 1.0 / K, dtype=DTYPE)
    assert M.entropy(onehot).item() == 0.0
    assert abs(M.entropy(uniform).item() - math.log(K)) < 1e-12


# ---------------------------------------------------------------- 샤프닝과 센터링
def test_entropy_decreases_as_teacher_temperature_decreases():
    g = make_logits(0.05)[0]
    hs = [M.entropy(torch.softmax(g / t, -1)).item() for t in (10.0, 1.0, 0.5, 0.1, 0.07, 0.04, 0.02)]
    assert all(a > b for a, b in zip(hs, hs[1:]))
    assert hs[0] < math.log(K) and abs(hs[0] - math.log(K)) < 0.01


def test_entropy_temperature_derivative_is_minus_beta_variance():
    """beta = 1/tau 에서 dh/dbeta = -beta Var_p(g). 유한 차분으로 확인."""
    g = make_logits(0.05)[0]

    def h(beta):
        return M.entropy(torch.softmax(g * beta, -1)).item()

    beta, eps = 12.0, 1e-5
    num = (h(beta + eps) - h(beta - eps)) / (2 * eps)
    p = torch.softmax(g * beta, -1)
    var = (p * g ** 2).sum() - (p * g).sum() ** 2
    assert abs(num - (-beta * var.item())) < 1e-6


def test_sharpening_only_goes_to_onehot_on_the_dominant_dimension():
    g = make_logits(0.05)
    for tau, bound in ((0.04, 1e-3), (0.01, 1e-12)):
        p = M.teacher_probs(g, ZERO, tau)
        assert M.entropy(p).max().item() < bound
        assert p.argmax(-1).eq(0).all()  # 모든 샘플이 같은 0번 차원에 몰림


def test_centering_only_goes_to_uniform():
    g = make_logits(0.05)
    c = g.mean(0, keepdim=True)
    h, jsd = stats(g, c, 1.0)
    assert math.log(K) - h < 5e-3
    assert jsd < 5e-3
    # 모든 샘플의 출력이 같으면(σ=0) 어떤 온도에서도 정확히 균등
    g0 = make_logits(0.0)
    for tau in (1.0, 0.1, 0.04, 0.001):
        h0, _ = stats(g0, g0.mean(0, keepdim=True), tau)
        assert abs(h0 - math.log(K)) < 1e-12


def test_both_gives_intermediate_entropy_and_sample_dependent_targets():
    g = make_logits(0.05)
    c = g.mean(0, keepdim=True)
    h_both, jsd_both = stats(g, c, 0.04)
    h_sharp, jsd_sharp = stats(g, ZERO, 0.04)
    h_cent, jsd_cent = stats(g, c, 1.0)
    assert h_sharp < 1e-3 and h_cent > math.log(K) - 5e-3
    assert 0.5 < h_both < math.log(K) - 0.3  # 두 극단 사이
    assert jsd_both > 0.5 > max(jsd_sharp, jsd_cent) + 0.4  # 샘플별 목표가 갈라짐(둘 중 하나만 쓰면 목표가 모두 같음)


def test_both_but_spread_over_temperature_too_small_stays_near_uniform():
    g = make_logits(0.01)
    h, _ = stats(g, g.mean(0, keepdim=True), 0.1)  # s/tau ~ 0.1
    assert math.log(K) - h < 0.01


def test_second_order_entropy_approximation():
    """h ~ log K - Var_k(r)/(2 tau^2), r = g - c. s/tau <= 0.5에서 1e-2 안."""
    for sigma, tau in ((0.01, 0.04), (0.02, 0.04), (0.05, 0.1)):
        g = make_logits(sigma)
        r = g - g.mean(0, keepdim=True)
        exact = M.entropy(M.teacher_probs(g, g.mean(0, keepdim=True), tau)).mean().item()
        approx = math.log(K) - r.var(dim=1, unbiased=False).mean().item() / (2 * tau ** 2)
        assert abs(exact - approx) < 2e-3


def test_centering_removes_any_vector_offset_in_steady_state():
    g = make_logits(0.05)
    offset = torch.randn(1, K, dtype=DTYPE)
    p1 = M.teacher_probs(g, g.mean(0, keepdim=True), 0.04)
    p2 = M.teacher_probs(g + offset, (g + offset).mean(0, keepdim=True), 0.04)
    assert torch.allclose(p1, p2, atol=1e-12)
    # 센터가 없으면 같은 오프셋이 확률을 바꾼다
    p3 = M.teacher_probs(g + offset * 0.5, ZERO, 0.04)
    p4 = M.teacher_probs(g, ZERO, 0.04)
    assert (p3 - p4).abs().max() > 0.1


# ---------------------------------------------------------------- 센터 EMA와 교사 EMA
@pytest.mark.parametrize("m", [0.9, 0.99, 0.999])
def test_center_ema_closed_form_after_n_steps(m):
    g = make_logits(0.05)
    c = torch.zeros(1, K, dtype=DTYPE)
    for _ in range(10):
        c = M.update_center(c, g, m)
    gbar = g.mean(0, keepdim=True)
    assert torch.allclose(c, (1 - m ** 10) * gbar, atol=1e-12)


def test_center_with_m_zero_is_instant_batch_mean_and_slow_m_keeps_collapse():
    g = make_logits(0.05)
    c0 = M.update_center(torch.zeros(1, K, dtype=DTYPE), g, 0.0)
    assert torch.allclose(c0, g.mean(0, keepdim=True))
    c = torch.zeros(1, K, dtype=DTYPE)
    for _ in range(10):
        c = M.update_center(c, g, 0.999)
    assert M.entropy(M.teacher_probs(g, c, 0.04)).mean().item() < 1e-3  # 10스텝 뒤에도 센터링이 거의 안 됨


def test_teacher_ema_one_step_and_ten_step_weights():
    torch.manual_seed(0)
    ts = [torch.randn(5, dtype=DTYPE)]
    t0 = ts[0].clone()
    students = [torch.randn(5, dtype=DTYPE) for _ in range(10)]
    lams = M.cosine_schedule(0.996, 1.0, 10)
    for lam, s in zip(lams, students):
        M.ema_update(ts, [s], lam.item())
    w0, w = M.ema_weights(lams)
    expected = w0 * t0 + sum(wi * si for wi, si in zip(w, students))
    assert torch.allclose(ts[0], expected, atol=1e-12)
    assert abs((w0 + w.sum()).item() - 1) < 1e-12


def test_ema_lambda_one_freezes_teacher_and_zero_copies_student():
    t = [torch.ones(3, dtype=DTYPE)]
    s = [torch.full((3,), 5.0, dtype=DTYPE)]
    M.ema_update(t, s, 1.0)
    assert torch.equal(t[0], torch.ones(3, dtype=DTYPE))
    M.ema_update(t, s, 0.0)
    assert torch.equal(t[0], s[0])


def test_cosine_schedule_endpoints_and_monotone():
    lam = M.cosine_schedule(0.996, 1.0, 1000)
    assert abs(lam[0].item() - 0.996) < 1e-12
    assert 1.0 - lam[-1].item() < 1e-4
    assert (lam[1:] >= lam[:-1]).all()
    lr = M.cosine_schedule(0.0005, 1e-6, 100, warmup_iters=10)
    assert lr[0].item() == 0.0 and abs(lr[10].item() - 0.0005) < 1e-12 and lr[-1].item() > 1e-6


def test_ema_weights_one_third_of_mass_in_last_tenth_for_100_epochs():
    """논문 설정(0.996 -> 1 코사인, ImageNet 배치 1024, 100 에폭)에서 교사 가중치의 분포."""
    T = 100 * 1251
    lam = M.cosine_schedule(0.996, 1.0, T)
    w0, w = M.ema_weights(lam)
    assert abs((w0 + w.sum()).item() - 1) < 1e-9
    assert w0.item() < 1e-100
    assert 0.30 < w[-T // 10:].sum().item() < 0.37


# ---------------------------------------------------------------- 멀티 크롭 손실
def make_multicrop(V, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn((2 + V) * B, K, generator=g, dtype=DTYPE) * 0.3
    t = torch.randn(2 * B, K, generator=g, dtype=DTYPE) * 0.3
    return s, t


@pytest.mark.parametrize("V", [0, 2, 6, 10])
def test_chunked_loss_equals_literal_eq3_divided_by_term_count(V):
    s, t = make_multicrop(V)
    c = t.mean(0, keepdim=True)
    tau_s, tau_t = 0.1, 0.04
    chunk_loss = M.dino_loss(s, t, c, tau_s, tau_t, 2 + V)
    tp = M.teacher_probs(t, c, tau_t).chunk(2)
    sl = [torch.log_softmax(x / tau_s, -1) for x in s.chunk(2 + V)]
    total, n = M.dino_loss_literal(list(tp), sl)
    assert n == M.n_loss_terms(V) == 2 * V + 2
    assert abs(chunk_loss.item() - (total / n).item()) < 1e-12


def test_two_crop_case_is_algorithm1_symmetric_form():
    s, t = make_multicrop(0)
    tau_s, tau_t = 0.1, 0.04
    c = t.mean(0, keepdim=True)
    t1, t2 = M.teacher_probs(t, c, tau_t).chunk(2)
    s1, s2 = (x / tau_s for x in s.chunk(2))
    alg1 = (M.cross_entropy(t1, torch.log_softmax(s2, -1)).mean() + M.cross_entropy(t2, torch.log_softmax(s1, -1)).mean()) / 2
    assert abs(alg1.item() - M.dino_loss(s, t, c, tau_s, tau_t, 2).item()) < 1e-12


def test_same_view_pairs_are_excluded_via_full_matrix():
    """모든 (교사 i, 학생 v) 교차 엔트로피 행렬에서 대각 (0,0), (1,1)만 빼고 평균한 값과 같다."""
    V = 3
    s, t = make_multicrop(V)
    c = t.mean(0, keepdim=True)
    q = M.teacher_probs(t, c, 0.04).chunk(2)
    ls = [torch.log_softmax(x / 0.1, -1) for x in s.chunk(2 + V)]
    mat = torch.stack([torch.stack([M.cross_entropy(q[i], ls[v]).mean() for v in range(2 + V)]) for i in range(2)])
    mask = torch.ones_like(mat)
    mask[0, 0] = mask[1, 1] = 0
    expected = (mat * mask).sum() / mask.sum()
    assert mask.sum().item() == 2 * V + 2
    assert abs(expected.item() - M.dino_loss(s, t, c, 0.1, 0.04, 2 + V).item()) < 1e-12
    full = mat.mean()  # 대각까지 넣으면 값이 달라진다
    assert abs(full.item() - expected.item()) > 1e-6


def test_teacher_gets_no_gradient_student_gradient_matches_closed_form():
    """역전파 한 번(갱신 없음). dL_term/ds_logits = (p_s - p_t) / tau_s (샘플 평균 B로 나눔)."""
    V = 2
    s, t = make_multicrop(V)
    s = s.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    c = t.detach().mean(0, keepdim=True)
    tau_s, tau_t = 0.1, 0.04
    loss = M.dino_loss(s, t, c, tau_s, tau_t, 2 + V)
    loss.backward()
    assert t.grad is None or float(t.grad.abs().max()) == 0.0  # 교사 쪽 기울기 0 (detach)
    n = M.n_loss_terms(V)
    q = M.teacher_probs(t.detach(), c, tau_t).chunk(2)
    expected = []
    for v in range(2 + V):
        sp = torch.softmax(s.detach().chunk(2 + V)[v] / tau_s, -1)
        grad = torch.zeros_like(sp)
        for iq in range(2):
            if v == iq:
                continue
            grad += (sp - q[iq]) / tau_s
        expected.append(grad / (B * n))
    assert torch.allclose(s.grad, torch.cat(expected), atol=1e-12)


def test_teacher_only_sees_global_crops_and_wrapper_matches_per_crop_forward():
    torch.manual_seed(0)
    backbone = M.TinyBackbone(patch_dim=6, dim=16)
    head = M.TinyDINOHead(16, K, nlayers=3, hidden_dim=32, bottleneck_dim=8)
    net = M.TinyMultiCropWrapper(backbone, head)
    glob = [torch.randn(B // 4, 9, 6, dtype=DTYPE) for _ in range(2)]  # 전역: 토큰 9
    loc = [torch.randn(B // 4, 3, 6, dtype=DTYPE) for _ in range(3)]  # 지역: 토큰 3
    out = net(glob + loc)
    assert out.shape == (5 * (B // 4), K)
    assert net.forward_calls == 2  # 해상도 두 종류 -> 앞먹임 두 번
    per_crop = torch.cat([head(backbone(c)) for c in glob + loc])
    assert torch.allclose(out, per_crop, atol=1e-12)
    t_out = net(glob)
    assert t_out.shape == (2 * (B // 4), K)


# ---------------------------------------------------------------- 머리와 계산량 산술
def test_head_logits_are_cosines_bounded_by_one():
    torch.manual_seed(0)
    head = M.TinyDINOHead(16, 128, nlayers=3, hidden_dim=32, bottleneck_dim=8)
    out = head(torch.randn(20, 16, dtype=DTYPE) * 10)
    assert out.abs().max().item() <= 1.0 + 1e-12


def test_head_param_count_formula_matches_module_and_vit_s_value():
    head = M.TinyDINOHead(16, 128, nlayers=3, hidden_dim=32, bottleneck_dim=8)
    actual = sum(p.numel() for p in head.parameters())
    assert actual == M.head_param_count(16, 128, nlayers=3, hidden_dim=32, bottleneck_dim=8)
    assert M.head_param_count(384, 65536) == 22_286_592  # 논문 표 1의 21M 백본과 같은 크기
    assert M.head_param_count(384, 65536, weight_g=True) == 22_286_592 + 65536


def test_random_unit_vector_logit_spread_and_entropy_formula():
    """무작위 단위벡터 코사인의 표준편차 ~ 1/sqrt(d), 엔트로피 ~ log K - s^2/2 (가우스 로짓, K 큼)."""
    Kb, d = 4096, 256
    gen = torch.Generator().manual_seed(1)
    z = torch.nn.functional.normalize(torch.randn(2, d, generator=gen, dtype=DTYPE), dim=-1)
    w = torch.nn.functional.normalize(torch.randn(Kb, d, generator=gen, dtype=DTYPE), dim=-1)
    cos = z @ w.t()
    assert abs(cos.std(dim=1, unbiased=False).mean().item() - 1 / math.sqrt(d)) < 0.005
    s = cos.std(dim=1, unbiased=False).mean().item() / 0.07
    h = M.entropy(torch.softmax(cos / 0.07, -1)).mean().item()
    assert abs(h - (math.log(Kb) - s ** 2 / 2)) < 0.02


def test_vit_s_macs_and_multicrop_cost_ratio():
    assert abs(M.vit_macs(197) / 1e9 - 4.54) < 0.01  # DeiT-S 약 4.6 GFLOPs
    r10 = M.multicrop_cost(10)[2] / M.multicrop_cost(0)[2]
    assert 1.6 < r10 < 1.7  # 표 8의 시간비 1.58보다 약간 큼(모형이 어림)
    assert M.crop_tokens(224) == 197 and M.crop_tokens(96) == 37
