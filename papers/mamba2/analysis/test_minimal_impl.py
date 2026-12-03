"""minimal_impl.py 성질 시험(순전파만, 학습 없음). 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초)"""
import math

import pytest
import torch
import torch.nn.functional as F

import minimal_impl as mi

torch.set_num_threads(1)
DT = torch.float64


def make(b=2, T=37, H=4, P=5, N=3, hx=None, hb=1, hc=1, seed=0, dtype=DT):
    """무작위 SSD 입력. loga <= 0 (a in (0, 1])."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)
    hx = H if hx is None else hx
    X = r(b, T, hx, P)
    loga = -torch.rand(b, T, H, generator=g, dtype=dtype) * 1.5
    return X, loga, r(b, T, hb, N), r(b, T, hc, N)


def close(a, b, tol=1e-11):
    return torch.allclose(a, b, atol=tol, rtol=0)


# ---- (a) = (b) = (c): 세 방식이 같은 값 ------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 3, 5, 8, 37, 64])
@pytest.mark.parametrize("pattern", ["MIS", "MCS", "MES", "MHS", "MSS", "GIS"])
def test_three_algorithms_agree_all_head_patterns(chunk, pattern):
    H = 4
    hx, hb, hc = mi.head_pattern(pattern, H, G=2)
    X, loga, B, C = make(H=H, hx=hx, hb=hb, hc=hc)
    y0, h0 = mi.ssd_linear(X, loga, B, C)
    y1, h1 = mi.ssd_quadratic(X, loga, B, C)
    y2, h2 = mi.ssd_chunked(X, loga, B, C, chunk=chunk)
    assert close(y0, y1) and close(h0, h1)
    assert close(y0, y2) and close(h0, h2)


def test_float32_agreement_is_rounding_level():
    X, loga, B, C = make(b=1, T=128, H=4, P=8, N=8, dtype=torch.float32)
    y0, _ = mi.ssd_linear(X, loga, B, C)
    for chunk in (16, 64):
        y2, _ = mi.ssd_chunked(X, loga, B, C, chunk=chunk)
        assert (y0 - y2).abs().max() < 1e-4 * y0.abs().max()


def test_matrix_form_is_the_sequence_transformation():
    """식 (3): y = M x, M_ji = C_j^T a_{j:i} B_i. 선형 재귀와 같다."""
    X, loga, B, C = make(T=20)
    M = mi.ssd_matrix(loga, B, C)
    y = torch.einsum("bhji,bihp->bjhp", M, mi.expand_heads(X, 4))
    y0, _ = mi.ssd_linear(X, loga, B, C)
    assert close(y, y0)
    assert (M.triu(1) == 0).all()  # 인과: 위삼각이 0


def test_chunk_size_extremes():
    """Q = T이면 대각 블록 하나(순수 2차 형태), Q = 1이면 대각 블록은 자기 항뿐이고 나머지가 모두 상태 경로."""
    X, loga, B, C = make(T=16)
    _, _, Yd, Yo = mi.ssd_chunked(X, loga, B, C, chunk=16, return_parts=True)
    yq, _ = mi.ssd_quadratic(X, loga, B, C)
    assert close(Yd, yq) and Yo.abs().max() < 1e-12
    _, _, Yd1, Yo1 = mi.ssd_chunked(X, loga, B, C, chunk=1, return_parts=True)
    Bh, Ch, Xh = (mi.expand_heads(t, 4) for t in (B, C, X))
    self_term = torch.einsum("bthn,bthn->bth", Ch, Bh)[..., None] * Xh
    assert close(Yd1, self_term)
    assert Yo1.abs().max() > 1e-3


def test_chunk_blocks_match_matrix_blocks():
    """대각 블록 출력 = 블록대각 M으로 곱한 것, 비대각 출력 = 나머지 M으로 곱한 것(원문 §6의 분해)."""
    T, Q = 24, 6
    X, loga, B, C = make(T=T)
    M = mi.ssd_matrix(loga, B, C)
    blk = torch.zeros_like(M)
    for k in range(T // Q):
        blk[..., k * Q:(k + 1) * Q, k * Q:(k + 1) * Q] = M[..., k * Q:(k + 1) * Q, k * Q:(k + 1) * Q]
    Xh = mi.expand_heads(X, 4)
    _, _, Yd, Yo = mi.ssd_chunked(X, loga, B, C, chunk=Q, return_parts=True)
    assert close(Yd, torch.einsum("bhji,bihp->bjhp", blk, Xh))
    assert close(Yo, torch.einsum("bhji,bihp->bjhp", M - blk, Xh))


# ---- 상태 전달: 초기 상태, 순서 분할(§8.2), 가변 길이(§8.3) --------------------------------------


@pytest.mark.parametrize("algo", ["linear", "quadratic", "chunked"])
def test_initial_state_and_sequence_parallel_split(algo):
    """긴 시퀀스를 둘로 나눠 앞 구간의 최종 상태를 뒤 구간의 초기 상태로 넘기면 전체와 같다."""
    X, loga, B, C = make(T=30, hx=4)
    fn = {"linear": mi.ssd_linear, "quadratic": mi.ssd_quadratic, "chunked": lambda *a, **k: mi.ssd_chunked(*a, chunk=7, **k)}[algo]
    y_full, h_full = fn(X, loga, B, C)
    s = 13
    ya, ha = fn(X[:, :s], loga[:, :s], B[:, :s], C[:, :s])
    yb, hb_ = fn(X[:, s:], loga[:, s:], B[:, s:], C[:, s:], h0=ha)
    assert close(torch.cat([ya, yb], 1), y_full) and close(hb_, h_full)


def test_variable_length_packing_with_zero_decay():
    """§8.3: 한 배치를 긴 시퀀스 하나로 이어 붙이고 두 번째 시퀀스의 첫 토큰에서 a_t = 0이면 서로 새지 않는다.
    선형·2차(stable segsum)는 a = 0을 정확히 다룬다. 원문 Listing 1의 로그 누적합 꼴(청크)은 a = 0이면 NaN이다(-inf - -inf)."""
    X, loga, B, C = make(b=1, T=24)
    s = 10
    loga0 = loga.clone()
    loga0[:, s] = -torch.inf
    for fn in (mi.ssd_linear, mi.ssd_quadratic):
        yp, hp = fn(X, loga0, B, C)
        y1, _ = fn(X[:, :s], loga[:, :s], B[:, :s], C[:, :s])
        y2, h2 = fn(X[:, s:], loga[:, s:], B[:, s:], C[:, s:])
        assert close(yp[:, :s], y1) and close(yp[:, s:], y2) and close(hp, h2)
    ych, _ = mi.ssd_chunked(X, loga0, B, C, chunk=8)
    assert torch.isnan(ych).any()  # 목록 1의 꼴은 정확한 0을 못 받는다(실제 커널은 seq_idx로 따로 처리하며 이 구현은 그것을 읽지 않았다)
    # a가 아주 작은 값(log a = -80)이면 청크 꼴도 새지 않는다
    loga1 = loga.clone()
    loga1[:, s] = -80.0
    ych, _ = mi.ssd_chunked(X, loga1, B, C, chunk=8)
    y2, _ = mi.ssd_linear(X[:, s:], loga[:, s:], B[:, s:], C[:, s:])
    assert close(ych[:, s:], y2, 1e-12)
    X2 = X.clone()
    X2[:, :s] += 5.0  # 앞 시퀀스를 바꿔도 뒤 시퀀스의 출력은 (e^-80 수준으로만) 변한다
    ych2, _ = mi.ssd_chunked(X2, loga1, B, C, chunk=8)
    assert close(ych[:, s:], ych2[:, s:], 1e-20)


def test_naive_and_stable_segsum_agree_in_float64():
    X, loga, B, C = make(T=32)
    y1, _ = mi.ssd_chunked(X, loga, B, C, chunk=8)
    y2, _ = mi.ssd_chunked(X, loga, B, C, chunk=8, naive_segsum=True)
    assert close(y1, y2, 1e-11)


# ---- 반분리 구조 (§3, 정의 3.1-3.2, 정리 3.5) -------------------------------------------------------


def test_off_diagonal_rank_bounded_by_state_size():
    """SSD의 M = L ∘ (C B^T)는 N-반분리: 대각 포함 아래삼각의 모든 부분행렬 랭크 <= N. 일반 N에서 등호(꽉 참)."""
    for N in (1, 2, 3, 5):
        _, loga, B, C = make(b=1, T=20, H=1, N=N, seed=N)
        M = mi.ssd_matrix(loga, B, C)[0, 0]
        assert mi.semiseparable_order(M) == N
    # 그에 비해 인과 마스크 L만(C B^T 없이)이면 1-반분리
    L = mi.semiseparable_mask(make(b=1, T=20, H=1, seed=1)[1])[0, 0]
    assert mi.semiseparable_order(L) == 1


def test_general_sss_dense_A_is_N_semiseparable():
    """식 (4)와 정리 3.5: 비구조 N×N 행렬 A_t로도 M은 N-반분리이고, 재귀(식 2)의 출력 = M x."""
    g = torch.Generator().manual_seed(3)
    T, N = 18, 4
    A = torch.randn(T, N, N, generator=g, dtype=DT) * 0.5
    B, C = torch.randn(T, N, generator=g, dtype=DT), torch.randn(T, N, generator=g, dtype=DT)
    M = mi.sss_matrix(A, B, C)
    assert mi.semiseparable_order(M) == N
    x = torch.randn(T, generator=g, dtype=DT)
    h = torch.zeros(N, dtype=DT)
    y = []
    for t in range(T):
        h = (A[t] @ h if t > 0 else 0) + B[t] * x[t]
        y.append(C[t] @ h)
    assert close(torch.stack(y), M @ x)


def test_diag_A_with_distinct_entries_is_not_SSD_form():
    """대각 A의 원소가 서로 다르면 M은 여전히 N-반분리지만 L ∘ (C B^T) 꼴이 아니다(Corollary 5.1은 스칼라×단위 A에서만).
    M / (C B̄^T)가 단일 1-반분리 마스크(순서 1)이어야 SSD 꼴인데, 원소가 같을 때만 순서 1이다."""
    g = torch.Generator().manual_seed(11)
    Bsz, T, N = 1, 14, 3
    delta = F.softplus(torch.randn(Bsz, T, 1, generator=g, dtype=DT))
    Bm, Cm = torch.randn(Bsz, T, N, generator=g, dtype=DT), torch.randn(Bsz, T, N, generator=g, dtype=DT)
    outs = {}
    for name, A in {"scalar": -torch.full((1, N), 0.7, dtype=DT), "distinct": -torch.tensor([[0.3, 0.9, 2.1]], dtype=DT)}.items():
        M = mi.selective_matrix(delta, A, Bm, Cm, "euler")[0, 0]
        G = torch.einsum("tn,sn->ts", Cm[0], Bm[0]) * delta[0, :, 0][None, :]  # C_t · (Δ_s B_s)
        R = (M / G).tril()
        R = torch.where(torch.tril(torch.ones(T, T, dtype=torch.bool)), R, torch.zeros_like(R))
        outs[name] = (mi.semiseparable_order(M), mi.semiseparable_order(R))
    assert outs["scalar"] == (N, 1)  # N-반분리이고 마스크는 1-반분리
    assert outs["distinct"][0] == N and outs["distinct"][1] > 1


def test_delta_rule_transition_is_semiseparable_but_not_ssd_form():
    """델타 규칙(DeltaNet, Gated DeltaNet)의 전이 A_t = a_t (I - β k k^T)는 비구조 N×N 행렬이라 Thm 3.5에 따라 M은 N-반분리이지만,
    스칼라×단위가 아니므로 L ∘ (C B^T) 꼴(SSD 쌍대성)이 아니다."""
    g = torch.Generator().manual_seed(21)
    T, N = 16, 4
    k = torch.randn(T, N, generator=g, dtype=DT)
    k = k / k.norm(dim=-1, keepdim=True)
    beta = torch.rand(T, generator=g, dtype=DT)
    a = torch.rand(T, generator=g, dtype=DT) * 0.5 + 0.5
    A = a[:, None, None] * (torch.eye(N, dtype=DT)[None] - beta[:, None, None] * k[:, :, None] * k[:, None, :])
    B, C = torch.randn(T, N, generator=g, dtype=DT), torch.randn(T, N, generator=g, dtype=DT)
    M = mi.sss_matrix(A, B, C)
    assert mi.semiseparable_order(M) == N
    G = C @ B.T
    R = torch.where(torch.tril(torch.ones(T, T, dtype=torch.bool)), M / G, torch.zeros_like(M))
    assert mi.semiseparable_order(R) > 1  # 1-반분리 마스크로 떨어지지 않음


# ---- Mamba-1과의 관계 (77번 구현과 일치) ------------------------------------------------------------


@pytest.mark.parametrize("disc", ["euler", "zoh"])
def test_scalar_identity_A_is_special_case_of_mamba1_diagonal_A(disc):
    """Mamba-1 대각 A에서 채널 D = H·P개가 머리 안에서 같은 A·Δ를 가지면 SSD. 77번에서 복사한 scan_sequential과 1e-12로 일치."""
    g = torch.Generator().manual_seed(5)
    b, T, H, P, N = 2, 25, 3, 4, 5
    u = torch.randn(b, T, H * P, generator=g, dtype=DT)
    dt = F.softplus(torch.randn(b, T, H, generator=g, dtype=DT) - 1)
    alpha = torch.rand(H, generator=g, dtype=DT) + 0.3
    Bm, Cm = torch.randn(b, T, N, generator=g, dtype=DT), torch.randn(b, T, N, generator=g, dtype=DT)
    A1 = (-alpha).repeat_interleave(P)[:, None].expand(H * P, N).contiguous()  # (D, N), 머리 안 채널이 같은 값, N 방향도 같음
    y1, h1 = mi.scan_sequential(u, dt.repeat_interleave(P, dim=2), A1, Bm, Cm, mode=disc)
    loga = dt * (-alpha)
    scale = dt if disc == "euler" else torch.expm1(loga) / (-alpha)
    X = u.reshape(b, T, H, P) * scale[..., None]
    for fn in (mi.ssd_linear, mi.ssd_quadratic, lambda *a: mi.ssd_chunked(*a, chunk=6)):
        y2, h2 = fn(X, loga, Bm[:, :, None], Cm[:, :, None])
        assert close(y2.reshape(b, T, H * P), y1, 1e-12)
        assert close(h2.reshape(b, H * P, N), h1, 1e-12)


def test_selective_matrix_equals_ssd_matrix_times_dt_columns():
    g = torch.Generator().manual_seed(8)
    b, T, N = 1, 16, 4
    dt = F.softplus(torch.randn(b, T, 1, generator=g, dtype=DT))
    Bm, Cm = torch.randn(b, T, N, generator=g, dtype=DT), torch.randn(b, T, N, generator=g, dtype=DT)
    A = -torch.full((1, N), 0.8, dtype=DT)
    M1 = mi.selective_matrix(dt, A, Bm, Cm, "euler")[0, 0]
    M2 = mi.ssd_matrix(dt * (-0.8), Bm[:, :, None], Cm[:, :, None])[0, 0] * dt[0, :, 0][None, :]
    assert close(M1, M2, 1e-12)


# ---- a_t = 1이면 선형 어텐션 (§4, 명제 4.1) ---------------------------------------------------------


def test_a_equals_one_is_causal_linear_attention():
    X, loga, B, C = make(T=25, H=3, hb=3, hc=3)
    loga = torch.zeros_like(loga)
    y, _ = mi.ssd_chunked(X, loga, B, C, chunk=6)
    assert close(y, mi.causal_linear_attention(C, B, X))
    # 마스크 L이 하삼각 1행렬이고, 2차 형태가 (L ∘ Q K^T) V
    L = mi.semiseparable_mask(loga)
    assert (L == torch.tril(torch.ones(25, 25, dtype=DT))).all()
    y2 = torch.einsum("bhji,bihp->bjhp", L * torch.einsum("bjhn,bihn->bhji", C, B), X)
    assert close(y, y2)


# ---- 인과성 -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("algo", ["linear", "quadratic", "chunked"])
def test_causality(algo):
    X, loga, B, C = make(T=30)
    fn = {"linear": mi.ssd_linear, "quadratic": mi.ssd_quadratic, "chunked": lambda *a: mi.ssd_chunked(*a, chunk=8)}[algo]
    y0, _ = fn(X, loga, B, C)
    X2, B2 = X.clone(), B.clone()
    X2[:, 20:] += 1.0
    B2[:, 20:] *= -2.0
    y1, _ = fn(X2, loga, B2, C)
    assert close(y0[:, :20], y1[:, :20], 1e-12) and (y0[:, 20:] - y1[:, 20:]).abs().max() > 1e-3


# ---- Mamba-2 블록과 LM ------------------------------------------------------------------------------


@pytest.mark.parametrize("disc", ["euler", "zoh"])
def test_block_three_algorithms_agree(disc):
    torch.manual_seed(1)
    u = torch.randn(2, 30, 16, dtype=DT)
    outs = []
    for algo in ("linear", "quadratic", "chunked"):
        torch.manual_seed(2)
        blk = Mamba2Block_(d_model=16, algo=algo, disc=disc)
        outs.append(blk(u))
    assert close(outs[0], outs[1], 1e-10) and close(outs[0], outs[2], 1e-10)


def Mamba2Block_(**kw):
    kw.setdefault("d_state", 8)
    kw.setdefault("headdim", 8)
    blk = mi.Mamba2Block(**kw)
    return blk.double()


@pytest.mark.parametrize("pattern", ["MIS", "MCS", "MES", "MHS", "MSS", "GIS"])
@pytest.mark.parametrize("algo", ["linear", "quadratic", "chunked"])
def test_block_step_equals_forward(pattern, algo):
    """토큰 하나씩 상태를 넘기는 step이 한 번에 계산한 forward와 같다(머리 패턴 6가지, 세 알고리즘)."""
    torch.manual_seed(3)
    H = 32 // 8
    hx, hb, hc = mi.head_pattern(pattern, H, G=2)
    blk = Mamba2Block_(d_model=16, ngroups=2, algo=algo, hx=hx, hb=hb, hc=hc)
    u = torch.randn(2, 21, 16, dtype=DT)
    y = blk(u)
    cache = {k: v.double() for k, v in blk.init_cache(2).items()}
    ys = []
    for t in range(21):
        o, cache = blk.step(u[:, t], cache)
        ys.append(o)
    assert close(torch.stack(ys, 1), y, 1e-10)


def test_block_causal_and_state_size_independent_of_length():
    torch.manual_seed(4)
    blk = Mamba2Block_(d_model=16)
    u = torch.randn(1, 40, 16, dtype=DT)
    y0 = blk(u)
    u2 = u.clone()
    u2[:, 25:] += 1
    y1 = blk(u2)
    assert close(y0[:, :25], y1[:, :25], 1e-12) and (y0[:, 25:] - y1[:, 25:]).abs().max() > 1e-3
    cache = {k: v.double() for k, v in blk.init_cache(1).items()}
    n0 = sum(v.numel() for v in cache.values())
    for t in range(30):
        _, cache = blk.step(u[:, t], cache)
    assert sum(v.numel() for v in cache.values()) == n0 == blk.H * blk.P * blk.N + blk.conv_dim * blk.K


def test_lm_step_equals_forward():
    torch.manual_seed(5)
    lm = mi.Mamba2LM(50, 16, 2, d_state=8, headdim=8, chunk=4).double()
    ids = torch.randint(0, 50, (2, 19))
    full = lm(ids)
    caches = [{k: v.double() for k, v in l.init_cache(2).items()} for l in lm.layers]
    outs = []
    for t in range(19):
        lo, caches = lm.step(ids[:, t], caches)
        outs.append(lo)
    assert close(torch.stack(outs, 1), full, 1e-9)


def test_extra_norm_is_after_gate_and_changes_output_scale():
    """게이트를 곱한 뒤 정규화: 출력 norm 입력의 RMS가 1(그룹별). 정규화 없는 블록과 다르다."""
    torch.manual_seed(6)
    n = mi.GatedRMSNorm(16, groups=2).double()
    y, z = torch.randn(3, 5, 16, dtype=DT), torch.randn(3, 5, 16, dtype=DT)
    o = n(y, z).reshape(3, 5, 2, 8)
    assert close(o.pow(2).mean(-1), torch.ones(3, 5, 2, dtype=DT), 5e-3)  # eps 1e-5 때문에 정확히 1은 아님
    yg = y.reshape(3, 5, 2, 8)
    before = (yg * torch.rsqrt(yg.pow(2).mean(-1, keepdim=True) + 1e-5)).reshape(3, 5, 16) * F.silu(z)  # 정규화 후 게이트(다른 순서)
    assert (n(y, z) - before).abs().max() > 1e-2


# ---- 파라미터·FLOPs·상태 산술 -----------------------------------------------------------------------


@pytest.mark.parametrize("kw", [dict(), dict(ngroups=2), dict(hx=1, hb=1, hc=4), dict(hx=1, hb=4, hc=1), dict(hx=4, hb=4, hc=4), dict(extra_norm=False)])
def test_block_param_formula_matches_module(kw):
    blk = mi.Mamba2Block(d_model=16, d_state=8, headdim=8, **kw)
    n = sum(p.numel() for p in blk.parameters())
    G = kw.get("ngroups", 1)
    f = mi.mamba2_block_params(16, E=2, N=8, P=8, K=4, G=G, hx=kw.get("hx"), hb=kw.get("hb"), hc=kw.get("hc"), extra_norm=kw.get("extra_norm", True))
    assert f["total"] == n


def test_lm_param_formula_matches_module():
    lm = mi.Mamba2LM(100, 32, 3, d_state=16, headdim=16)
    assert sum(p.numel() for p in lm.parameters()) == mi.mamba2_lm_params(100, 32, 3, N=16, P=16)


def test_ssd_flops_closed_form_and_scaling():
    # Q = N = P이면 청크 하나당 8N³ + 3N² 이고 총 T(8N² + 3N)
    for N in (16, 64, 128):
        assert mi.ssd_flops(4096, N, N, N)["total"] == pytest.approx(4096 * (8 * N * N + 3 * N))
    # T에 선형, N에 거의 제곱
    f = lambda T, N: mi.ssd_flops(T, N, N, N)["total"]
    assert f(8192, 64) / f(4096, 64) == pytest.approx(2.0)
    assert 3.9 < f(4096, 128) / f(4096, 64) < 4.1
    # 순수 2차 형태는 T²
    assert mi.quadratic_flops(8192, 64, 64) / mi.quadratic_flops(4096, 64, 64) == pytest.approx(4.0)


def test_state_memory_formula():
    # 상태 크기는 문맥 길이와 무관하고 N에 비례(conv 상태는 N과 약하게)
    a, b = mi.mamba2_state_elems(2560, 64, N=64), mi.mamba2_state_elems(2560, 64, N=128)
    assert 1.9 < b / a < 2.0
    assert mi.mamba2_state_elems(2560, 64, N=128) == 64 * (5120 * 128 + (5120 + 256) * 4)
