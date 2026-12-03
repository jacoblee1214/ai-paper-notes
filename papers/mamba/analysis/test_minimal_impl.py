"""minimal_impl.py 성질 시험(순전파만, 학습 없음). 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초)"""
import math

import pytest
import torch
import torch.nn.functional as F

import minimal_impl as mi

torch.set_num_threads(1)
DT = torch.float64


def make(Bsz=2, L=40, D=6, N=5, seed=0, selective=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=DT)
    u = r(Bsz, L, D)
    A = -torch.arange(1, N + 1, dtype=DT).repeat(D, 1) * (0.5 + torch.rand(D, 1, generator=g, dtype=DT))
    if selective:
        delta = F.softplus(r(Bsz, L, D) - 1.0)
        return u, delta, A, r(Bsz, L, N), r(Bsz, L, N)
    delta = F.softplus(r(D) - 1.0)
    return u, delta, A, r(D, N), r(D, N)


# ---- (a) = (b): 세 스캔이 같은 값 --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["zoh", "euler"])
@pytest.mark.parametrize("L", [1, 2, 7, 40, 97])
def test_three_scans_agree(L, mode):
    u, delta, A, Bm, Cm = make(L=L)
    y0, h0 = mi.scan_sequential(u, delta, A, Bm, Cm, mode)
    y1, h1 = mi.scan_associative(u, delta, A, Bm, Cm, mode)
    assert torch.allclose(y0, y1, atol=1e-12) and torch.allclose(h0, h1, atol=1e-12)
    for chunk in (1, 5, 16, 64):
        y2, h2 = mi.scan_chunked(u, delta, A, Bm, Cm, mode, chunk=chunk)
        assert torch.allclose(y0, y2, atol=1e-12) and torch.allclose(h0, h2, atol=1e-12)


def test_selective_scan_with_skip_and_gate():
    u, delta, A, Bm, Cm = make(seed=3)
    D = torch.randn(u.shape[-1], dtype=DT)
    z = torch.randn_like(u)
    ys = [mi.selective_scan(u, delta, A, Bm, Cm, D=D, z=z, scan=s)[0] for s in ("sequential", "associative", "chunked")]
    assert torch.allclose(ys[0], ys[1], atol=1e-12) and torch.allclose(ys[0], ys[2], atol=1e-12)
    y_plain = mi.scan_sequential(u, delta, A, Bm, Cm)[0]
    assert torch.allclose(ys[0], (y_plain + u * D) * F.silu(z), atol=1e-12)


def test_gradients_agree_between_scans():
    """기울기 값 비교(가중치 갱신 없음): 순차 재귀와 결합 스캔의 미분이 같다."""
    grads = []
    for fn in (mi.scan_sequential, mi.scan_associative):
        u, delta, A, Bm, Cm = make(L=24, seed=5)
        u.requires_grad_(); delta.requires_grad_(); Bm.requires_grad_()
        y, _ = fn(u, delta, A, Bm, Cm)
        (y ** 2).sum().backward()
        grads.append((u.grad, delta.grad, Bm.grad))
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-9)


# ---- (c) LTI: 재귀 = 합성곱, 선택적이면 합성곱이 성립하지 않음 -------------------------------------


@pytest.mark.parametrize("mode", ["zoh", "euler"])
def test_lti_recurrence_equals_convolution(mode):
    u, delta, A, Bm, Cm = make(selective=False, L=60)
    y_rec = mi.lti_ssm(u, delta, A, Bm, Cm, mode, "recurrence")
    assert torch.allclose(y_rec, mi.lti_ssm(u, delta, A, Bm, Cm, mode, "conv_direct"), atol=1e-12)
    assert torch.allclose(y_rec, mi.lti_ssm(u, delta, A, Bm, Cm, mode, "conv_fft"), atol=1e-10)


def test_lti_kernel_is_shift_invariant_toeplitz():
    """LTI이면 M[t, s]가 t-s만의 함수(토플리츠). 같은 (A, B, C)를 시간에 상수로 두고 selective_matrix로도 확인."""
    u, delta, A, Bm, Cm = make(selective=False, L=20)
    Bsz, L, D = u.shape
    d = delta[None, None].expand(Bsz, L, D)
    M = mi.selective_matrix(d, A, Bm, Cm)  # (B, D, L, L)
    a, b = mi.discretize(delta[None, None], A, Bm)
    K = mi.lti_kernel(a[0, 0], b[0, 0], Cm, L)
    for t in range(L):
        for s in range(t + 1):
            assert torch.allclose(M[:, :, t, s], K[:, t - s].expand(Bsz, D), atol=1e-12)


def test_selective_is_not_a_convolution():
    u, delta, A, Bm, Cm = make(selective=True, L=20, seed=7)
    M = mi.selective_matrix(delta, A, Bm, Cm)
    y_dense = torch.einsum("bdts,bsd->btd", M, u)
    assert torch.allclose(y_dense, mi.scan_sequential(u, delta, A, Bm, Cm)[0], atol=1e-12)  # 행렬 꼴은 정확
    # 대각 성분 M[t, t] = C_t · b_t 이 시점마다 다르다 -> 어떤 단일 커널 K도 M[t, s] = K[t-s]를 만들 수 없다
    diag = torch.diagonal(M, dim1=-2, dim2=-1)  # (B, D, L)
    assert diag.std(dim=-1).min() > 1e-3
    # 시점 0의 커널(M[:, 0] 열)로 합성곱하면 틀린다
    K0 = M[:, :, :, 0][0]  # (D, L)  = 시점 0에 입력이 들어왔을 때의 응답
    y_conv = mi.causal_conv_direct(u[:1], K0)
    assert (y_conv - mi.scan_sequential(u, delta, A, Bm, Cm)[0][:1]).abs().max() > 1e-2


# ---- 이산화: ZOH 식 (4), 극한 -----------------------------------------------------------------


def test_zoh_formula_against_matrix_form():
    """대각이라 원소별로 쓴 b가 식 (4)의 행렬 꼴 (ΔA)^-1 (exp(ΔA) - I) ΔB와 같다(대각 행렬로 직접 계산)."""
    torch.manual_seed(0)
    N = 4
    A = -torch.rand(N, dtype=DT) - 0.2
    Bv = torch.randn(N, dtype=DT)
    dl = 0.37
    mat = torch.linalg.inv(dl * torch.diag(A)) @ (torch.matrix_exp(dl * torch.diag(A)) - torch.eye(N, dtype=DT)) @ (dl * Bv)
    a, b = mi.discretize(torch.full((1, 1, 1), dl, dtype=DT), A[None], Bv[None, None], "zoh")
    assert torch.allclose(b[0, 0, 0], mat, atol=1e-12)
    assert torch.allclose(a[0, 0, 0], torch.exp(dl * A), atol=1e-12)


def test_delta_limits():
    A = torch.tensor([[-1.0, -2.0]], dtype=DT)
    Bm = torch.tensor([[[0.7, -0.3]]], dtype=DT)
    for dl, (a_exp, b_exp) in {1e-8: (1.0, 0.0), 1e3: (0.0, None)}.items():
        a, b = mi.discretize(torch.full((1, 1, 1), dl, dtype=DT), A, Bm, "zoh")
        assert torch.allclose(a, torch.full_like(a, a_exp), atol=1e-6)
        if b_exp is not None:
            assert b.abs().max() < 1e-7  # Δ -> 0: 입력 무시
        else:
            assert torch.allclose(b, -Bm / A, atol=1e-12)  # Δ -> ∞: b -> -B/A, 이전 상태는 지워짐(a -> 0)


def test_zoh_vs_euler_b_differ_by_first_order():
    A = torch.tensor([[-1.0]], dtype=DT)
    Bm = torch.ones(1, 1, 1, dtype=DT)
    for dl in (1e-3, 1e-2, 1e-1):
        _, bz = mi.discretize(torch.full((1, 1, 1), dl, dtype=DT), A, Bm, "zoh")
        _, be = mi.discretize(torch.full((1, 1, 1), dl, dtype=DT), A, Bm, "euler")
        rel = ((bz - be) / bz).abs().item()
        assert abs(rel - dl / 2) < dl ** 2  # (e^x - 1)/x = 1 + x/2 + ..., x = ΔA, 상대 차이 ≈ Δ/2


# ---- Theorem 1 -----------------------------------------------------------------------------


def test_theorem1_gated_rnn():
    """N=1, A=-1, B=1, s_Δ = Linear, τ_Δ = softplus  =>  g_t = σ(Linear(x_t)), h_t = (1-g_t) h_{t-1} + g_t x_t."""
    g = torch.Generator().manual_seed(1)
    L = 50
    x = torch.randn(1, L, 1, generator=g, dtype=DT)
    w, c = 1.7, -0.4
    lin = w * x + c  # Linear(x) (편향은 선형에 흡수, 증명 부록 C)
    delta = F.softplus(lin)
    A = -torch.ones(1, 1, dtype=DT)
    one = torch.ones(1, L, 1, dtype=DT)
    y, _ = mi.scan_sequential(x, delta, A, one, one, "zoh")
    gate = torch.sigmoid(lin[0, :, 0])
    h, ref = 0.0, []
    for t in range(L):
        h = (1 - gate[t]) * h + gate[t] * x[0, t, 0]
        ref.append(h)
    assert torch.allclose(y[0, :, 0], torch.stack(ref), atol=1e-12)
    a, b = mi.discretize(delta, A, one, "zoh")
    assert torch.allclose(a[..., 0, 0] + b[..., 0, 0], torch.ones(1, L, dtype=DT), atol=1e-12)  # a + b = 1


def test_theorem1_needs_zoh_not_euler():
    """공식 코드의 B 이산화(Δ·B)로 바꾸면 Theorem 1이 정확히는 성립하지 않는다: b = softplus(s) != σ(s), a + b != 1."""
    s_ = torch.linspace(-4, 4, 9, dtype=DT).view(1, 9, 1)
    delta = F.softplus(s_)
    A = -torch.ones(1, 1, dtype=DT)
    one = torch.ones(1, 9, 1, dtype=DT)
    a, b = mi.discretize(delta, A, one, "euler")
    assert torch.allclose(b[0, :, 0, 0], delta[0, :, 0])
    assert (a[0, :, 0, 0] + b[0, :, 0, 0] - 1).abs().max() > 0.1


# ---- 선택성: 변동 간격 걸러내기, 경계 재설정 -----------------------------------------------------


def test_variable_spacing_selective_filters_noise_but_lti_cannot():
    """§3.5.2 '변동 간격': Δ_t = 0인 시점(잡음)은 상태에 영향을 주지 않는다. 잡음을 끼운 입력의 최종 상태 = 잡음을 뺀 입력의 최종 상태."""
    u, _, A, _, _ = make(Bsz=1, L=30, D=4, N=3, seed=11)
    delta = torch.full((1, 30, 4), 0.5, dtype=DT)
    Bm = torch.randn(1, 30, 3, dtype=DT)
    Cm = torch.randn(1, 30, 3, dtype=DT)
    noise = torch.zeros(30, dtype=torch.bool)
    noise[[3, 4, 11, 12, 13, 20, 27]] = True
    d_sel = delta.clone()
    d_sel[:, noise] = 0.0
    _, h_noisy = mi.scan_sequential(u, d_sel, A, Bm, Cm)
    keep = ~noise
    _, h_clean = mi.scan_sequential(u[:, keep], delta[:, keep], A, Bm[:, keep], Cm[:, keep])
    assert torch.allclose(h_noisy, h_clean, atol=1e-12)
    # 같은 Δ를 모든 시점에 쓰는 LTI: 잡음 자리가 상태를 바꾸고 간격이 다르면 결과가 다르다
    _, h_lti = mi.scan_sequential(u, delta, A, Bm, Cm)
    assert (h_lti - h_clean).abs().max() > 1e-3


def test_large_delta_resets_state():
    """§3.5.2 '경계 재설정': 시점 t0에 Δ -> ∞이면 a_t0 -> 0이므로 t0 이후 출력이 t0 이전 입력에 의존하지 않는다."""
    u, delta, A, Bm, Cm = make(Bsz=1, L=30, seed=2)
    t0 = 12
    delta = delta.clone()
    delta[:, t0] = 1e4
    y0, _ = mi.scan_sequential(u, delta, A, Bm, Cm)
    u2 = u.clone()
    u2[:, :t0] = torch.randn_like(u2[:, :t0])
    y1, _ = mi.scan_sequential(u2, delta, A, Bm, Cm)
    assert torch.allclose(y0[:, t0:], y1[:, t0:], atol=1e-12)
    assert (y0[:, :t0] - y1[:, :t0]).abs().max() > 1e-3


# ---- 블록: 인과성, 상태 크기, step = forward --------------------------------------------------


def tiny_block(scan="sequential", disc="zoh", d=16):
    torch.manual_seed(0)
    return mi.MambaBlock(d, d_state=8, scan=scan, disc=disc).double()


def test_scans_agree_inside_block():
    h = torch.randn(2, 33, 16, dtype=DT)
    ys = [tiny_block(s)(h) for s in ("sequential", "associative", "chunked")]
    assert torch.allclose(ys[0], ys[1], atol=1e-10) and torch.allclose(ys[0], ys[2], atol=1e-10)


def test_block_is_causal():
    blk = tiny_block()
    h = torch.randn(2, 40, 16, dtype=DT)
    y0 = blk(h)
    h2 = h.clone()
    h2[:, 25:] = torch.randn_like(h2[:, 25:])
    y1 = blk(h2)
    assert torch.allclose(y0[:, :25], y1[:, :25], atol=1e-12)
    assert (y0[:, 25:] - y1[:, 25:]).abs().max() > 1e-4


@pytest.mark.parametrize("disc", ["zoh", "euler"])
def test_step_equals_forward(disc):
    blk = tiny_block(disc=disc)
    h = torch.randn(2, 37, 16, dtype=DT)
    y = blk(h)
    cache = tuple(c.double() for c in blk.init_cache(2))
    ys = torch.stack([blk.step(h[:, t], cache) for t in range(h.shape[1])], 1)
    assert torch.allclose(y, ys, atol=1e-10)


def test_state_size_independent_of_length():
    blk = tiny_block()
    cache = tuple(c.double() for c in blk.init_cache(2))
    shapes0 = [tuple(c.shape) for c in cache]
    for t in range(200):
        blk.step(torch.randn(2, 16, dtype=DT), cache)
    assert [tuple(c.shape) for c in cache] == shapes0
    assert sum(c.numel() for c in cache) == 2 * blk.d_inner * (blk.d_state + blk.d_conv)


def test_lm_step_equals_forward_and_cache_constant():
    torch.manual_seed(1)
    lm = mi.MambaLM(50, 16, 3, d_state=4).double()
    ids = torch.randint(0, 50, (2, 30))
    logits = lm(ids)
    caches = [tuple(c.double() for c in b.init_cache(2)) for b in lm.blocks]
    out = torch.stack([lm.step(ids[:, t], caches) for t in range(30)], 1)
    assert torch.allclose(logits, out, atol=1e-9)
    assert sum(c.numel() for cs in caches for c in cs) == 2 * mi.ssm_state_elems(16, 3, N=4)


# ---- 파라미터 수 산술이 실제 모듈과 맞는가 ------------------------------------------------------


@pytest.mark.parametrize("d,N,E", [(16, 8, 2), (64, 16, 2), (48, 4, 3)])
def test_block_param_formula_matches_module(d, N, E):
    blk = mi.MambaBlock(d, d_state=N, expand=E)
    assert sum(p.numel() for p in blk.parameters()) == mi.block_params(d, E=E, N=N)["total"]


def test_lm_param_formula_matches_module():
    lm = mi.MambaLM(100, 32, 4, d_state=16)
    assert sum(p.numel() for p in lm.parameters()) == mi.lm_params(100, 32, 4)


def test_block_params_dominated_by_3ED2():
    """원문 §3.4: 블록 파라미터의 대부분은 3ED². D가 커질수록 비율이 1에 가깝다."""
    ratios = [3 * 2 * d * d / mi.block_params(d)["total"] for d in (256, 1024, 2048, 4096)]
    assert ratios == sorted(ratios) and ratios[-1] > 0.95 and ratios[0] > 0.85
