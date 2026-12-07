"""minimal_impl.py 성질 시험. 실행(저장소 루트): tools/memguard.sh 1024 .venv/bin/python -m pytest flashattention4/analysis -q
CPU, numpy, 무작위 텐서(고정 시드), 길이 <= 512, 차원 <= 128, 배치 <= 4. 학습 없음."""
import math

import numpy as np
import pytest

import minimal_impl as mi

LOG2_65504 = math.log2(65504.0)


def qkv(shape=(2, 3, 256, 64), seed=0, qscale=1.0, dtype=np.float64):
    g = np.random.default_rng(seed)
    Q, K, V = (g.standard_normal(shape) for _ in range(3))
    return (qscale * Q).astype(dtype), K.astype(dtype), V.astype(dtype)


# ---- roofline: 논문 표 재현 ---------------------------------------------------------------------


def test_roofline_forward_table1():
    assert mi.roofline_forward(128, 128, 128) == dict(mma=1024.0, smem=768.0, exp=1024.0)
    assert mi.roofline_forward(256, 128, 128) == dict(mma=2048.0, smem=1536.0, exp=2048.0)


def test_roofline_backward_table3():
    b1 = mi.roofline_backward(128, 128, 128)
    assert (b1["mma"], b1["smem_ops"], b1["smem_ds"], b1["smem_dq"], b1["smem"], b1["exp"]) == (2560, 2048, 256, 1024, 3328, 1024)
    b2 = mi.roofline_backward(128, 128, 128, two_cta=True)
    assert b2["smem"] == 2688 and b2["mma"] == 2560
    assert b1["smem"] / b1["mma"] == pytest.approx(1.30) and b2["smem"] / b2["mma"] == pytest.approx(1.05)


def test_exp_over_mma_closed_form():
    """T_exp / T_MMA = F / (4 d mufu). B200은 d < 128이면 지수 연산이 MMA보다 길다. H100은 d < 64부터."""
    for hw, F, mufu in [(mi.B200, 8192, 16), (mi.H100, 4096, 16), (mi.B300, 8192, 32)]:
        for d in (32, 64, 128, 192):
            r = mi.roofline_forward(256, 128, d, hw)
            assert r["exp"] / r["mma"] == pytest.approx(F / (4 * d * mufu))
    assert mi.roofline_forward(256, 128, 64)["exp"] > mi.roofline_forward(256, 128, 64)["mma"]
    assert mi.roofline_forward(256, 128, 64, mi.H100)["exp"] == mi.roofline_forward(256, 128, 64, mi.H100)["mma"]


# ---- 다항식 exp2 ----------------------------------------------------------------------------------

GRID = (np.arange(0, 1 << 18, dtype=np.float64) / (1 << 18))


@pytest.mark.parametrize("deg,bound", [(1, 4.0e-2), (2, 2.2e-3), (3, 9.0e-5), (4, 3.2e-6), (5, 1.6e-7)])
def test_poly_relative_error_on_dense_grid(deg, bound):
    """[0,1) 위 2^18점 결정적 격자. 논문 Table 2의 FP32 열(8.77e-5, 3.05e-6, 1.44e-7)과 같은 크기."""
    y = mi.exp2_poly(GRID.astype(np.float32), deg).astype(np.float64)
    assert np.abs(y / np.exp2(GRID) - 1).max() < bound


def test_poly_degree3_hits_paper_value():
    y = mi.exp2_poly(GRID.astype(np.float32), 3).astype(np.float64)
    assert np.abs(y / np.exp2(GRID) - 1).max() == pytest.approx(8.77e-5, rel=0.01)


def test_poly_integer_part_is_exact_exponent_shift():
    """2^(x+k) = 2^k 2^x: 정수 k를 더해도 상대 오차가 변하지 않는다(정수부는 지수 필드 덧셈)."""
    x = (np.arange(0, 4096) / 4096).astype(np.float32)
    base = mi.exp2_poly(x, 3)
    for k in (-100, -20, -1, 1, 7, 30):
        shifted = mi.exp2_poly(x + np.float32(k), 3)
        assert np.array_equal(shifted, np.ldexp(base, k).astype(np.float32))


def test_poly_valid_range_and_breakdown_below_minus_126():
    x = np.linspace(-126, 8, 20001).astype(np.float32)
    assert np.abs(mi.exp2_poly(x, 3).astype(np.float64) / np.exp2(x.astype(np.float64)) - 1).max() < 9e-5
    # x < -126 에서는 정수 덧셈 합성이 틀리지만 절댓값이 2^-126 이하라 attention 합에는 영향이 없다
    xb = np.linspace(-127, -126.01, 100).astype(np.float32)
    assert np.abs(mi.exp2_poly(xb, 3).astype(np.float64)).max() <= 2.0 ** -126


def test_poly_bf16_rounding_hides_degree3_error():
    """bf16로 반올림하면 차수 3 이상의 오차가 반올림 오차에 묻힌다(논문 §3.1.3). 일치율 >= 98.5%, 1 ULP 안 100%."""
    t = mi.round_bf16(np.exp2(GRID).astype(np.float32))
    y = mi.round_bf16(mi.exp2_poly(GRID.astype(np.float32), 3))
    assert (t == y).mean() > 0.985
    assert np.abs(y.astype(np.float64) - t).max() <= 2.0 ** -7 + 1e-12
    y1 = mi.round_bf16(mi.exp2_poly(GRID.astype(np.float32), 1))
    assert (t == y1).mean() < 0.2                       # 차수 1은 묻히지 않는다


# ---- 온라인 softmax attention: 정확성 ---------------------------------------------------------------


@pytest.mark.parametrize("tau", [0, 2, 8, 12])
@pytest.mark.parametrize("causal", [False, True])
def test_float64_matches_reference_for_any_tau(tau, causal):
    """정확한 산술에서는 tau와 상관없이 같다: O_final / l_final 이 낡은 최댓값의 척도를 지운다."""
    Q, K, V = qkv()
    O, lse, _ = mi.flash4_forward(Q, K, V, block_n=64, tau=tau, causal=causal, dtype=np.float64)
    R, lse_r = mi.reference_attention(Q, K, V, causal=causal)
    assert np.allclose(O, R, atol=1e-12, rtol=0)
    assert np.allclose(lse, lse_r, atol=1e-12, rtol=0)      # 낡은 m으로도 lse = (m + log2 l) ln2 가 정확


@pytest.mark.parametrize("block_n", [32, 100, 128, 512])
def test_block_size_independent(block_n):
    Q, K, V = qkv((2, 200, 32))
    O, _, _ = mi.flash4_forward(Q, K, V, block_n=block_n, tau=8, dtype=np.float64)
    assert np.allclose(O, mi.reference_attention(Q, K, V)[0], atol=1e-12, rtol=0)


def test_float32_error_within_rounding_bound():
    Q, K, V = qkv((4, 512, 128), seed=1, dtype=np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    O, _, st = mi.flash4_forward(Q, K, V, block_n=128, tau=8)
    bound = mi.hardware_free_bound_fp32(512, st["n_blocks"], float(np.abs(V).max()))
    err = np.abs(O - R).max()
    assert err < bound and err < 5e-6


@pytest.mark.parametrize("deg", [3, 4, 5])
def test_poly_attention_error_within_perturbation_bound(deg):
    """각 p에 상대 오차 eps를 주면 softmax 가중치 L1 변화가 2eps/(1-eps) 이하라 |dO| <= 2eps/(1-eps) max|v| (03 3.4절)."""
    Q, K, V = qkv((2, 256, 64), seed=2, dtype=np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    eps = {3: 8.8e-5, 4: 3.1e-6, 5: 1.5e-7}[deg]
    O, _, _ = mi.flash4_forward(Q, K, V, block_n=128, tau=8, exp2_mode="poly", poly_degree=deg)
    vmax = float(np.abs(V).max())
    assert np.abs(O - R).max() < 2 * eps / (1 - eps) * vmax + mi.hardware_free_bound_fp32(256, 2, vmax)


def test_mixed_emulation_between_exact_and_poly():
    Q, K, V = qkv((2, 256, 64), seed=3, dtype=np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    e_exact = np.abs(mi.flash4_forward(Q, K, V, 128, 8)[0] - R).max()
    e_poly = np.abs(mi.flash4_forward(Q, K, V, 128, 8, exp2_mode="poly", poly_degree=3)[0] - R).max()
    e_mix = np.abs(mi.flash4_forward(Q, K, V, 128, 8, exp2_mode="mixed", poly_degree=3, emu_freq=8)[0] - R).max()
    assert e_exact < e_mix <= e_poly * 1.05 and e_poly < 1e-4


def test_bf16_P_error_bound():
    """P를 bf16으로 내려 PV에 넣어도 (합 l은 반올림 전) |dO| <= 2^-8 max|v|."""
    Q, K, V = qkv((2, 256, 64), seed=4, dtype=np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    O, _, _ = mi.flash4_forward(Q, K, V, 128, 8, p_dtype="bf16")
    assert np.abs(O - R).max() < 2.0 ** -8 * float(np.abs(V).max())


# ---- tau = 0 은 FA1·FA2식 매번 재스케일과 같다 ---------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("causal", [False, True])
def test_tau0_bitwise_equals_fa2_style(dtype, causal):
    Q, K, V = qkv((2, 192, 32), seed=5, dtype=dtype)
    O0 = mi.flash2_style_forward(Q, K, V, block_n=48, causal=causal, dtype=dtype)
    O1, _, _ = mi.flash4_forward(Q, K, V, block_n=48, tau=0, causal=causal, dtype=dtype)
    assert np.array_equal(O0, O1)


def test_tau_positive_is_close_but_not_bitwise():
    Q, K, V = qkv((2, 256, 32), seed=6, qscale=3.0, dtype=np.float32)
    O0 = mi.flash2_style_forward(Q, K, V, block_n=32)
    O8, _, _ = mi.flash4_forward(Q, K, V, block_n=32, tau=8)
    assert np.allclose(O0, O8, atol=2e-5, rtol=0)


# ---- 낡은 최댓값의 지수 상한 (오버플로 위험) --------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 5.0, 50.0])
@pytest.mark.parametrize("tau", [0, 4, 8, 12])
def test_exponent_never_exceeds_tau(scale, tau):
    """불변식 m_true - m_stale <= tau 이므로 모든 p = 2^(s - m_stale) <= 2^tau."""
    Q, K, V = qkv((2, 256, 64), seed=7, qscale=scale, dtype=np.float32)
    O, _, st = mi.flash4_forward(Q, K, V, block_n=64, tau=tau)
    assert st["max_log2_p"] <= tau + 1e-4
    assert np.isfinite(O).all()


def test_large_logits_x50_accurate():
    Q, K, V = qkv((2, 512, 64), seed=8, qscale=50.0, dtype=np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    for mode in ("exact", "poly"):
        O, lse, _ = mi.flash4_forward(Q, K, V, block_n=128, tau=8, exp2_mode=mode)
        assert np.isfinite(O).all() and np.isfinite(lse).all()
        assert np.abs(O - R).max() < 2e-3


def test_rescale_counts():
    """점수가 교환 가능하면 tau=0의 행당 재스케일은 조화수 H_T(T=4: 2.083). tau >= 4 이면 첫 블록 한 번뿐."""
    Q, K, V = qkv((4, 512, 128), seed=9, dtype=np.float32)
    rows = 4 * 512
    c = {t: mi.flash4_forward(Q, K, V, 128, t)[2]["n_rescale"] / rows for t in (0, 2, 4, 8)}
    assert c[0] == pytest.approx(sum(1 / j for j in range(1, 5)), abs=0.1)
    assert c[2] < c[0] and c[4] == pytest.approx(1.0, abs=0.01) and c[8] == pytest.approx(1.0, abs=0.01)


def test_warp_group_makes_tau0_rescale_almost_always():
    """32행 단위로 동기하면 tau=0에서도 거의 모든 블록이 재스케일(그룹 안 어느 행이든 최댓값이 오르므로). tau=8은 첫 블록뿐."""
    Q, K, V = qkv((4, 512, 128), seed=9, dtype=np.float32)
    rows = 4 * 512
    c0 = mi.flash4_forward(Q, K, V, 128, 0, rescale_group=32)[2]["n_rescale"] / rows
    c8 = mi.flash4_forward(Q, K, V, 128, 8, rescale_group=32)[2]["n_rescale"] / rows
    assert c0 > 3.9 and c8 < 1.1


def test_ramp_input_stale_max_stays_within_tau():
    """점수가 천천히 오르는 입력에서도 낡은 최댓값의 지연은 tau를 넘지 않는다."""
    Q = np.ones((1, 4, 1), dtype=np.float32)
    K = (np.linspace(0, 40, 512)[None, :, None] / mi.LOG2E).astype(np.float32)
    V = np.random.default_rng(10).standard_normal((1, 512, 1)).astype(np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    for tau in (0, 8, 16):
        O, _, st = mi.flash4_forward(Q, K, V, block_n=128, tau=tau)
        assert st["max_log2_p"] <= tau + 1e-3 and np.abs(O - R).max() < 1e-5


def test_fp16_P_saturates_when_tau_too_large():
    """P를 fp16으로 내릴 때 2^tau 가 65504(log2 = 15.99)를 넘으면 포화한다. 공식 코드의 assert와 같은 이유."""
    Q = np.ones((1, 4, 1), dtype=np.float32)
    K = (np.concatenate([np.zeros(128), np.full(384, 16.9)])[None, :, None] / mi.LOG2E).astype(np.float32)
    V = np.random.default_rng(11).standard_normal((1, 512, 1)).astype(np.float32)
    R = mi.reference_attention(Q, K, V)[0]
    ok, _, st8 = mi.flash4_forward(Q, K, V, block_n=128, tau=8, p_dtype="fp16")
    assert np.isfinite(ok).all() and np.abs(ok - R).max() < 1e-5
    with np.errstate(all="ignore"):
        bad, _, st17 = mi.flash4_forward(Q, K, V, block_n=128, tau=17, p_dtype="fp16")
    assert st17["max_log2_p"] > LOG2_65504 and not np.isfinite(bad).all()


def test_rescale_group_rescales_more_but_same_answer():
    Q, K, V = qkv((2, 256, 64), seed=12, qscale=4.0, dtype=np.float32)
    O1, _, s1 = mi.flash4_forward(Q, K, V, block_n=64, tau=8, rescale_group=1)
    O32, _, s32 = mi.flash4_forward(Q, K, V, block_n=64, tau=8, rescale_group=32)
    assert s32["n_rescale"] >= s1["n_rescale"]
    assert np.allclose(O1, O32, atol=2e-5, rtol=0)


# ---- 마스크 ---------------------------------------------------------------------------------------


def test_causal_matches_reference_with_poly():
    Q, K, V = qkv((2, 256, 64), seed=13, dtype=np.float32)
    R = mi.reference_attention(Q, K, V, causal=True)[0]
    O, _, _ = mi.flash4_forward(Q, K, V, block_n=64, tau=8, causal=True, exp2_mode="poly")
    assert np.abs(O - R).max() < 1e-4


def test_fully_masked_rows_give_zero_not_nan():
    """전부 가려진 행: 출력 0, lse = -inf, NaN 없음. 앞쪽 블록만 가려진 행도 맞아야 한다."""
    Q, K, V = qkv((2, 8, 16), seed=14, dtype=np.float32)
    nq, nk = 8, 8
    mask = np.ones((nq, nk), dtype=bool)
    mask[2, :] = False                        # 전부 가려진 행
    mask[5, :4] = False                       # 앞 블록(block_n=4)만 가려진 행
    for tau in (0, 8):
        for mode in ("exact", "poly"):
            O, lse, _ = mi.flash4_forward(Q, K, V, block_n=4, tau=tau, mask=mask, exp2_mode=mode)
            assert np.isfinite(O).all() and np.all(O[:, 2] == 0) and np.all(np.isneginf(lse[:, 2]))
            R, lse_r = mi.reference_attention(Q, K, V, mask=mask)
            assert np.abs(O - R).max() < 1e-4
            assert np.allclose(lse[:, [0, 1, 3, 4, 5, 6, 7]], lse_r[:, [0, 1, 3, 4, 5, 6, 7]], atol=1e-4)


# ---- 혼용 비율 ------------------------------------------------------------------------------------


@pytest.mark.parametrize("freq,start,expected", [(16, 1, 0.125), (10, 1, 0.1875), (8, 1, 0.25), (0, 0, 0.0), (32, 1, 0.0625)])
def test_emulation_fraction_matches_repo_rule(freq, start, expected):
    """공식 코드의 apply_exp2_convert 규칙을 행 128개에 적용한 비율. 논문 §3.1.3의 "10-25%" 안(또는 아래)이다."""
    assert mi.emulation_mask(128, freq, 4, start).mean() == pytest.approx(expected)


# ---- 2-CTA 역전파 dQ 분해 (논문 §3.2.3) ---------------------------------------------------------------


def test_two_cta_dq_same_value_half_the_atomics():
    g = np.random.default_rng(15)
    M, N, d = 256, 128, 64
    dS = [g.standard_normal((M, N)) for _ in range(2)]
    K = [g.standard_normal((N, d)) for _ in range(2)]
    q1, a1 = mi.dq_one_cta(dS, K)
    q2, a2 = mi.dq_two_cta(dS, K)
    assert np.allclose(q1, q2, atol=1e-10)
    assert a1 == 2 * M * d and a2 == M * d and a1 == 2 * a2
