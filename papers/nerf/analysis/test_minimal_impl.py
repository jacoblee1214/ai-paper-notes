"""minimal_impl.py의 성질 시험. 학습 없음, 무작위 초기화, float64 순전파와 autograd 값 하나씩만 쓴다."""
import math

import pytest
import torch

from minimal_impl import (
    NeRFMLP,
    alpha_from_density,
    composite,
    composite_back_to_front,
    composite_official,
    count_params,
    density_gradient_closed_form,
    encoding_gradient_norm_sq,
    exact_integral,
    hierarchical_samples,
    interval_lengths,
    positional_encoding,
    render_weights,
    sample_pdf,
    stratified_samples,
    stratified_samples_official,
    transmittance,
)

torch.set_num_threads(1)
D = torch.float64


def rand_ray(N=64, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    t = torch.sort(torch.rand(N + 1, generator=g, dtype=D) * 4 + 2)[0]
    sigma = torch.rand(N, generator=g, dtype=D) * scale
    color = torch.rand(N, 3, generator=g, dtype=D)
    return t, sigma, color, interval_lengths(t)


# ------------------------------------------------------------ 구적의 성질

def test_constant_density_closed_form():
    """밀도·색이 상수이면 식 1은 c(1 − exp(−σ(tf−tn)))이고, 구간을 몇 개로 나눠도 식 3이 정확히 같다."""
    tn, tf, s0 = 2.0, 6.0, 0.7
    c = torch.tensor([0.2, 0.5, 0.9], dtype=D)
    ref = c * (1 - math.exp(-s0 * (tf - tn)))
    for N in (1, 2, 7, 64, 512):
        t = torch.linspace(tn, tf, N + 1, dtype=D)
        delta = interval_lengths(t)
        C, _, _ = composite(torch.full((N,), s0, dtype=D), c.expand(N, 3), delta)
        assert torch.allclose(C, ref, atol=1e-13)


def test_piecewise_constant_exact_against_dense_integral():
    """구간 상수 σ, c 이면 식 3은 식 1의 참값(조밀 적분)과 같다(구적 오차 없음). 오차는 조밀 적분의 사다리꼴 오차뿐."""
    t = torch.tensor([1.0, 1.5, 2.5, 2.7, 4.0, 5.0], dtype=D)
    sigma = torch.tensor([0.5, 3.0, 0.0, 2.0, 1.0], dtype=D)
    color = torch.rand(5, 3, generator=torch.Generator().manual_seed(1), dtype=D)

    def idx(tt):
        return (torch.bucketize(tt, t[1:-1], right=True)).clamp(0, 4)

    C, _, _ = composite(sigma, color, interval_lengths(t))
    ref = exact_integral(lambda x: sigma[idx(x)], lambda x: color[idx(x)], 1.0, 5.0, n=400001)
    assert torch.allclose(C, ref, atol=2e-5)  # 불연속점 때문에 조밀 적분 쪽 오차가 1/n 정도


def test_quadrature_first_order_for_smooth_density():
    """σ가 연속이고 매끄러우면 식 3(표본점 값을 구간 전체에 씀)의 오차는 N에 1차로 줄어든다."""
    sig = lambda x: 2 + torch.sin(3 * x)
    col = lambda x: torch.stack([0.5 + 0.5 * torch.cos(2 * x), x / 4, torch.ones_like(x) * 0.3], -1)
    ref = exact_integral(sig, col, 0.0, 2.0)
    errs = []
    for N in (16, 32, 64, 128, 256):
        t = torch.linspace(0, 2, N + 1, dtype=D)
        C, _, _ = composite(sig(t[:-1]), col(t[:-1]), interval_lengths(t))
        errs.append((C - ref).abs().max().item())
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    assert all(1.8 < r < 2.2 for r in ratios), ratios


def test_transmittance_monotone_and_weights_sum():
    """T_1 = 1, T 는 단조 감소, w ≥ 0, Σ w = 1 − exp(−Σσδ) ≤ 1 (망원 합)."""
    for seed in range(5):
        t, sigma, color, delta = rand_ray(seed=seed)
        w, T = render_weights(sigma, delta)
        assert T[0] == 1.0
        assert bool((T[1:] <= T[:-1]).all())
        assert bool((w >= 0).all())
        tail = torch.exp(-(sigma * delta).sum())
        assert torch.allclose(w.sum(), 1 - tail, atol=1e-13)
        assert w.sum() <= 1.0
        assert torch.allclose(w, T - torch.cat([T[1:], tail[None]]), atol=1e-13)  # w_i = T_i − T_{i+1}


def test_zero_density_gives_zero_and_opaque_gives_first_color():
    t, sigma, color, delta = rand_ray()
    C0, w0, _ = composite(torch.zeros_like(sigma), color, delta)
    assert torch.all(C0 == 0) and torch.all(w0 == 0)
    big = torch.zeros_like(sigma)
    big[10] = 1e6
    C, w, _ = composite(big, color, delta)
    assert torch.allclose(C, color[10], atol=1e-9)
    assert torch.allclose(w[10], torch.tensor(1.0, dtype=D))


def test_over_operator_equivalence_and_order_dependence():
    """식 3은 앞에서 뒤로의 알파 합성이고 뒤에서 앞으로의 재귀와 같다. 표본 순서를 바꾸면 결과가 다르다(비가환)."""
    t, sigma, color, delta = rand_ray()
    C, _, _ = composite(sigma, color, delta)
    assert torch.allclose(C, composite_back_to_front(sigma, color, delta), atol=1e-13)
    perm = torch.randperm(len(sigma), generator=torch.Generator().manual_seed(0))
    Cp, _, _ = composite(sigma[perm], color[perm], delta[perm])
    assert not torch.allclose(C, Cp, atol=1e-3)


def test_interval_split_invariance():
    """σ, c가 같은 구간을 둘로 쪼개도 합성 결과가 같다(α = 1−(1−α1)(1−α2)). 계층 샘플링의 합집합 평가가 안전한 이유."""
    t, sigma, color, delta = rand_ray(N=10)
    C, _, _ = composite(sigma, color, delta)
    k = 4
    frac = 0.3
    d2 = torch.cat([delta[:k], delta[k:k + 1] * frac, delta[k:k + 1] * (1 - frac), delta[k + 1:]])
    s2 = torch.cat([sigma[:k + 1], sigma[k:k + 1], sigma[k + 1:]])
    c2 = torch.cat([color[:k + 1], color[k:k + 1], color[k + 1:]])
    C2, _, _ = composite(s2, c2, d2)
    assert torch.allclose(C, C2, atol=1e-13)


def test_density_gradient_closed_form_matches_autograd():
    """∂Ĉ/∂σ_j = δ_j [T_{j+1} c_j − Σ_{i>j} w_i c_i] 가 autograd와 같다(가중치 갱신 없음, 기울기 값 한 번)."""
    t, sigma, color, delta = rand_ray(N=12, seed=3)
    s = sigma.clone().requires_grad_(True)
    jac = torch.autograd.functional.jacobian(lambda x: composite(x, color, delta)[0], s)  # (3, N)
    ours = density_gradient_closed_form(sigma, color, delta)  # (N, 3)
    assert torch.allclose(jac.T, ours, atol=1e-12)


def test_gradient_vanishes_when_color_equals_color_behind():
    """c_j 가 그 뒤에서 합성되는 색(Σ_{i>j} (T_i/T_{j+1}) α_i c_i)과 같으면 σ_j 에 대한 기울기가 0이다."""
    t, sigma, color, delta = rand_ray(N=12, seed=4)
    j = 5
    w, T = render_weights(sigma, delta)
    T_next = T[j] * torch.exp(-sigma[j] * delta[j])
    behind = (w[j + 1:, None] * color[j + 1:]).sum(0) / T_next
    c2 = color.clone()
    c2[j] = behind
    g = density_gradient_closed_form(sigma, c2, delta)
    assert torch.allclose(g[j], torch.zeros(3, dtype=D), atol=1e-12)


def test_official_composite_differs_only_by_last_interval_and_eps():
    """공식 코드의 마지막 δ=1e10, 누적곱의 1e-10 은 논문 식 3과 다르다. 마지막 표본의 밀도가 양수이면 그 표본이 모든 남은 투과를 가져간다."""
    t, _, _, _ = rand_ray(N=32)
    t = t[:-1]
    g = torch.Generator().manual_seed(2)
    raw_s = torch.randn(32, generator=g, dtype=D)
    raw_c = torch.randn(32, 3, generator=g, dtype=D)
    rgb, w, acc = composite_official(raw_s, raw_c, t)
    if raw_s[-1] > 0:
        assert acc.item() == pytest.approx(1.0, abs=1e-6)  # 마지막 표본이 남은 투과를 모두 가져감
    else:
        assert acc.item() < 1.0
    # 마지막을 뺀 31개 표본(31개 간격)은 논문 식과 같은 α를 쓴다
    delta = interval_lengths(t)
    a_paper = alpha_from_density(torch.relu(raw_s[:-1]), delta)
    a_code = 1 - torch.exp(-torch.relu(raw_s[:-1]) * delta)
    assert torch.allclose(a_paper, a_code)
    # 마지막 표본: 논문(N개 구간 필요)에는 정의가 없고 코드는 불투명하게 처리
    if raw_s[-1] > 0:
        T_last = torch.exp(-(torch.relu(raw_s[:-1]) * delta).sum())
        assert w[-1].item() == pytest.approx(T_last.item(), rel=1e-6)


# ------------------------------------------------------------ 표본 추출

def test_stratified_one_sample_per_bin():
    u = torch.rand(64, generator=torch.Generator().manual_seed(0), dtype=D)
    t = stratified_samples(2.0, 6.0, 64, u)
    bins = torch.linspace(2.0, 6.0, 65, dtype=D)
    assert bool(((t >= bins[:-1]) & (t < bins[1:])).all())


def test_official_stratified_has_half_width_end_bins():
    """공식 코드 변형: 첫 칸은 [tn, 첫 중점], 마지막 칸은 [마지막 중점, tf] 로 폭이 균등 N등분의 절반이다."""
    N, tn, tf = 8, 0.0, 7.0
    lo = stratified_samples_official(tn, tf, N, torch.zeros(N, dtype=D))
    hi = stratified_samples_official(tn, tf, N, torch.ones(N, dtype=D))
    width = hi - lo
    assert width[0].item() == pytest.approx(0.5) and width[-1].item() == pytest.approx(0.5)
    assert torch.allclose(width[1:-1], torch.ones(N - 2, dtype=D))
    # 논문 식 2는 폭 (tf−tn)/N = 0.875 의 균등 칸
    assert (tf - tn) / N == pytest.approx(0.875)


def test_inverse_cdf_hits_cdf_and_counts_follow_weights():
    """결정적 격자 u 로 뽑은 표본의 CDF 가 u 와 같고, 칸별 표본 수가 N_f·ŵ_i 에서 1 이내이다."""
    g = torch.Generator().manual_seed(0)
    M, Nf = 20, 128
    bins = torch.sort(torch.rand(M + 1, generator=g, dtype=D))[0] * 10
    w = torch.rand(M, generator=g, dtype=D) ** 3  # 치우친 가중치
    u = (torch.arange(Nf, dtype=D) + 0.5) / Nf
    s = sample_pdf(bins, w, Nf, u=u)
    assert bool(((s >= bins[0]) & (s <= bins[-1])).all())
    assert bool((s[1:] >= s[:-1]).all())  # 단조
    pdf = w / w.sum()
    cdf = torch.cat([torch.zeros(1, dtype=D), pdf.cumsum(0)])
    idx = torch.bucketize(s, bins[1:-1], right=True)
    F = cdf[idx] + pdf[idx] * (s - bins[idx]) / (bins[idx + 1] - bins[idx])
    assert torch.allclose(F, u, atol=1e-12)
    counts = torch.bincount(idx, minlength=M).to(D)
    assert bool(((counts - Nf * pdf).abs() < 1.0).all())
    # 경험 CDF 와 참 CDF 의 최대 차이 ≤ 1/Nf (Kolmogorov 거리)
    grid = torch.linspace(float(bins[0]), float(bins[-1]), 2001, dtype=D)
    gi = torch.bucketize(grid, bins[1:-1], right=True)
    Fg = cdf[gi] + pdf[gi] * (grid - bins[gi]) / (bins[gi + 1] - bins[gi])
    emp = (s[None, :] <= grid[:, None]).to(D).mean(1)
    assert (emp - Fg).abs().max().item() <= 1.0 / Nf + 1e-12


def test_zero_weight_bins_get_no_samples_unless_eps():
    bins = torch.arange(6, dtype=D)
    w = torch.tensor([0.0, 1.0, 0.0, 3.0, 0.0], dtype=D)
    u = (torch.arange(64, dtype=D) + 0.5) / 64
    s = sample_pdf(bins, w, 64, u=u)
    inside = ((s >= 1) & (s <= 2)) | ((s >= 3) & (s <= 4))
    assert bool(inside.all())
    s_eps = sample_pdf(bins, w, 64, u=u, eps=1e-5)  # 공식 코드 형식
    assert bool(((s_eps >= 1) & (s_eps <= 2) | (s_eps >= 3) & (s_eps <= 4)).float().mean() > 0.99)


def test_official_deterministic_grid_includes_endpoints():
    """공식 코드의 det 모드는 u=linspace(0,1,N)이라 가장 앞·뒤 경계를 그대로 표본으로 낸다."""
    bins = torch.arange(6, dtype=D)
    w = torch.ones(5, dtype=D)
    s = sample_pdf(bins, w, 9, eps=1e-5)
    assert s[0].item() == pytest.approx(0.0) and s[-1].item() == pytest.approx(5.0)


def test_hierarchical_concentrates_on_surface_and_shapes():
    """얇은 껍질(큰 σ)이 있는 광선에서 Nc=64, Nf=128 계층 샘플링은 껍질 근처에 표본을 몰아 준다. 모양과 합집합 정렬도 확인."""
    Nc, Nf = 64, 128
    t = torch.linspace(2.0, 6.0, Nc + 1, dtype=D)[:-1]
    sigma_fn = lambda x: 80.0 * torch.exp(-0.5 * ((x - 4.0) / 0.05) ** 2)
    delta = interval_lengths(t, last=1e10)
    w, _ = render_weights(sigma_fn(t), delta)
    union, fine = hierarchical_samples(t, w, Nf, u=(torch.arange(Nf, dtype=D) + 0.5) / Nf)
    assert fine.shape == (Nf,) and union.shape == (Nc + Nf,)
    assert bool((union[1:] >= union[:-1]).all())
    near = ((fine - 4.0).abs() < 0.25).float().mean().item()
    assert near > 0.9  # 균등 표본이면 0.5/4 = 12.5%
    # 논문 문장 그대로(w[:-1], 표본 구간)와 공식(w[1:-1], 중점 구간)은 같은 칸 수가 아니다
    _, f_paper = hierarchical_samples(t, w, Nf, u=(torch.arange(Nf, dtype=D) + 0.5) / Nf, official=False)
    assert f_paper.shape == fine.shape


def test_hierarchical_union_improves_quadrature():
    """같은 광선에서 거친 표본 64개만 쓴 합성보다, 계층 표본 합집합 192개를 쓴 합성이 참값에 더 가깝다(밀도를 아는 장면)."""
    Nc, Nf = 64, 128
    sigma_fn = lambda x: 80.0 * torch.exp(-0.5 * ((x - 4.0) / 0.05) ** 2)
    col = lambda x: torch.stack([torch.sin(x), torch.cos(x), x / 6], -1)
    ref = exact_integral(sigma_fn, col, 2.0, 6.0, n=400001)
    t = torch.linspace(2.0, 6.0, Nc + 1, dtype=D)[:-1]
    err_c = (composite(sigma_fn(t), col(t), interval_lengths(t, last=4.0 - 0))[0] - ref).abs().max()
    d = interval_lengths(t, last=1e10)
    w, _ = render_weights(sigma_fn(t), d)
    union, _ = hierarchical_samples(t, w, Nf, u=(torch.arange(Nf, dtype=D) + 0.5) / Nf)
    # 마지막 간격은 tf 까지 (6.0 − 마지막 표본)
    dd = torch.cat([union[1:] - union[:-1], (6.0 - union[-1]).reshape(1)])
    err_f = (composite(sigma_fn(union), col(union), dd)[0] - ref).abs().max()
    assert err_f < err_c


# ------------------------------------------------------------ 위치 부호화

def test_positional_encoding_shape_and_range():
    p = torch.rand(5, 3, dtype=D) * 2 - 1
    assert positional_encoding(p, 10).shape == (5, 60)   # 논문: 3·2L
    assert positional_encoding(p, 4).shape == (5, 24)
    assert positional_encoding(p, 10, include_input=True).shape == (5, 63)  # 공식 코드
    assert positional_encoding(p, 10).abs().max() <= 1


def test_positional_encoding_spectrum_is_dyadic_lines():
    """p∈[−1,1) 균등 격자에서 γ 의 각 성분은 DFT 에서 정확히 한 칸(2^k)에만 에너지를 가진다."""
    n, L = 4096, 10
    p = (torch.arange(n, dtype=D) / n * 2 - 1)[:, None]
    g = positional_encoding(p, L)  # (n, 2L): 열 2k = sin, 2k+1 = cos
    spec = torch.fft.rfft(g, dim=0).abs()
    for k in range(L):
        for c in (2 * k, 2 * k + 1):
            top = spec[:, c].argmax().item()
            assert top == 2 ** k
            others = spec[:, c].clone()
            others[top] = 0
            assert others.max() < 1e-8 * spec[top, c]


def test_linear_span_contains_only_dyadic_frequencies():
    """γ 의 선형 결합은 2^k 주파수만 정확히 만든다: 정수 주파수 8 은 L≥4 에서 잔차 0, 주파수 3, 5, 1000 은 거의 0이 못 됨.
    MLP 의 비선형 층이 조합 주파수를 만드는 것은 별개이다(이 시험은 첫 층 이전의 선형 표현만 본다)."""
    n = 4096
    p = (torch.arange(n, dtype=D) / n * 2 - 1)[:, None]

    def resid(freq, L):
        G = positional_encoding(p, L)
        y = torch.sin(math.pi * freq * p[:, 0])
        sol = torch.linalg.lstsq(G, y[:, None]).solution
        return ((G @ sol)[:, 0] - y).pow(2).mean().item() / y.pow(2).mean().item()

    assert resid(8, 10) < 1e-20
    assert resid(8, 3) > 0.9   # L=3 은 1, 2, 4 만 있어서 8 을 표현하지 못함
    assert resid(3, 10) > 0.9
    assert resid(5, 10) > 0.9
    assert resid(1000, 10) > 0.9  # 2^10 = 1024 > 1000 이지만 2의 거듭제곱이 아니라 선형 표현은 불가


def test_encoding_gradient_norm_closed_form():
    p = torch.tensor([[0.3], [-0.7], [0.0]], dtype=D, requires_grad=True)
    L = 10
    for pi in (True, False):
        jac = torch.autograd.functional.jacobian(lambda x: positional_encoding(x, L, pi=pi), p)  # (3, 2L, 3, 1)
        for i in range(3):
            n2 = jac[i, :, i, 0].pow(2).sum().item()
            assert n2 == pytest.approx(encoding_gradient_norm_sq(L, pi), rel=1e-12)


def test_official_encoding_is_pi_times_lower_frequency():
    """공식 코드는 sin(2^k p) 로 π 가 없다. 논문 식 4 와 같은 주파수가 되려면 입력을 π 배 해야 한다."""
    p = torch.rand(7, 3, dtype=D) * 2 - 1
    assert torch.allclose(positional_encoding(p, 10, pi=True), positional_encoding(math.pi * p, 10, pi=False))
    assert not torch.allclose(positional_encoding(p, 10, pi=True), positional_encoding(p, 10, pi=False))


# ------------------------------------------------------------ 구조와 크기

def test_mlp_param_counts_and_shapes():
    torch.manual_seed(0)
    m = NeRFMLP()
    assert (m.dx, m.dd) == (63, 27)
    x = torch.rand(6, 3) * 2 - 1
    d = torch.nn.functional.normalize(torch.randn(6, 3), dim=-1)
    s, c = m(x, d)
    assert s.shape == (6,) and c.shape == (6, 3)
    assert count_params(m) == 595_844  # 공식 구조: 입력 63, skip 재연결, 시선 27
    # 논문 5 MB 주장: 거친+정밀 두 망, float32
    mb = 2 * count_params(m) * 4 / 1e6
    assert 4.5 < mb < 5.0


def test_density_independent_of_view_direction():
    """3절: 밀도는 x 만의 함수, 색은 (x, d) 의 함수."""
    torch.manual_seed(1)
    m = NeRFMLP()
    x = torch.rand(8, 3) * 2 - 1
    d1 = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
    d2 = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
    s1, c1 = m(x, d1)
    s2, c2 = m(x, d2)
    assert torch.equal(s1, s2)
    assert not torch.allclose(c1, c2)
