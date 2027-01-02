"""minimal_impl.py의 결정적 성질 확인. 학습 없음, float64, CPU. 실행: pytest lora/analysis -q"""
import math

import pytest
import torch

import minimal_impl as M

DT = M.DT


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=gen(seed), dtype=DT)


def make_layer(d_in=48, d_out=40, r=4, alpha=8.0, mode="alpha_over_r", init="gaussian", seed=1):
    return M.LoRALinear(rand(d_out, d_in, seed=seed), bias=rand(d_out, seed=seed + 1), r=r, alpha=alpha,
                        mode=mode, init=init, generator=gen(seed + 2))


def set_B(layer, seed=9):
    with torch.no_grad():
        layer.B.copy_(rand(*layer.B.shape, seed=seed))


# ---- 초기화와 항등성 -------------------------------------------------------
@pytest.mark.parametrize("init", ["gaussian", "kaiming_uniform"])
def test_B_zero_init_is_identity(init):
    L = make_layer(init=init)
    x = rand(5, 48, seed=3)
    base = x @ L.W0.T + L.bias
    assert torch.equal(L.forward(x), base)  # 정확히 같음(어댑터 항이 0)
    assert L.delta_w().abs().max() == 0


def test_attention_identity_at_init():
    att = M.MiniAttention(d_model=32, n_heads=4, r=2, alpha=2.0, seed=0)
    x = rand(2, 7, 32, seed=4)
    y = att.forward(x)
    # LoRA 없는 같은 어텐션
    plain = M.MiniAttention(d_model=32, n_heads=4, r=2, alpha=2.0, seed=0)
    plain.q.A = torch.zeros_like(plain.q.A)
    plain.v.A = torch.zeros_like(plain.v.A)
    assert torch.allclose(y, plain.forward(x), atol=0, rtol=0)


# ---- 병합 ------------------------------------------------------------------
def test_merge_equals_unmerged_and_unmerge_recovers():
    L = make_layer()
    set_B(L)
    x = rand(6, 48, seed=5)
    y0 = L.forward(x)
    W_orig = L.W0.clone()
    L.merge()
    assert torch.allclose(L.forward(x), y0, atol=1e-12, rtol=1e-12)
    assert not torch.allclose(L.W0, W_orig)
    L.unmerge()
    assert torch.allclose(L.W0, W_orig, atol=1e-13)
    assert torch.allclose(L.forward(x), y0, atol=1e-12)


def test_attention_merge_equivalence_and_only_q_v_change():
    att = M.MiniAttention(d_model=32, n_heads=4, r=3, alpha=6.0, seed=1)
    set_B(att.q, 11), set_B(att.v, 12)
    x = rand(2, 9, 32, seed=6)
    y0 = att.forward(x)
    k0, o0 = att.k_W.clone(), att.o_W.clone()
    att.q.merge(), att.v.merge()
    assert torch.allclose(att.forward(x), y0, atol=1e-12)
    assert torch.equal(att.k_W, k0) and torch.equal(att.o_W, o0)
    # 출력은 원래 어텐션(어댑터 없음)과 달라졌다
    base = M.MiniAttention(d_model=32, n_heads=4, r=3, alpha=6.0, seed=1)
    assert (base.forward(x) - y0).abs().max() > 1e-3


def test_low_precision_merge_is_not_lossless():
    W0 = rand(64, 64, seed=7)
    dW = 1e-2 * rand(64, 64, seed=8)
    e64 = M.merge_roundtrip_error(W0, dW, torch.float64)
    e32 = M.merge_roundtrip_error(W0, dW, torch.float32)
    ebf = M.merge_roundtrip_error(W0, dW, torch.bfloat16)
    assert e64 < 1e-14 and e32 < 1e-6 and ebf > 1e-4
    assert e64 < e32 < ebf


def test_batched_multi_adapter_equals_per_task_merged():
    d_in, d_out, r, T, n = 32, 24, 3, 4, 10
    W0 = rand(d_out, d_in, seed=1)
    As, Bs = rand(T, r, d_in, seed=2), rand(T, d_out, r, seed=3)
    ids = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0, 0, 2])
    x = rand(n, d_in, seed=4)
    s = 2.0 / r
    y = M.batched_multi_adapter(x, W0, As, Bs, ids, s)
    ref = torch.stack([x[i] @ (W0 + s * Bs[ids[i]] @ As[ids[i]]).T for i in range(n)])
    assert torch.allclose(y, ref, atol=1e-12)


# ---- 랭크와 배율 -----------------------------------------------------------
def test_rank_and_param_count():
    L = make_layer(d_in=48, d_out=40, r=4)
    set_B(L)
    assert torch.linalg.matrix_rank(L.delta_w()).item() == 4
    assert L.n_trainable() == M.lora_params_matrix(48, 40, 4) == 4 * 88
    L2 = make_layer(r=1)
    set_B(L2)
    assert torch.linalg.matrix_rank(L2.delta_w()).item() == 1


def test_alpha_over_r_is_rank_invariant_for_replicated_directions():
    """rank-1 방향 u v^T를 r번 복제한 (B, A)는 BA = r u v^T. s = alpha/r이면 delta_W = alpha u v^T로 r에 무관."""
    u, v = rand(20, seed=1), rand(30, seed=2)
    outs = []
    for r in (1, 4, 16, 64):
        L = M.LoRALinear(rand(20, 30, seed=3), r=r, alpha=8.0)
        with torch.no_grad():
            L.B.copy_(u[:, None].repeat(1, r))
            L.A.copy_(v[None, :].repeat(r, 1))
        outs.append(L.delta_w())
    for o in outs[1:]:
        assert torch.allclose(o, outs[0], atol=1e-10)
    assert torch.allclose(outs[0], 8.0 * torch.outer(u, v), atol=1e-12)


def test_scale_modes():
    assert M.lora_scale(8, 4) == 2.0
    assert M.lora_scale(8, 64, "alpha_over_sqrt_r") == 1.0
    assert M.lora_scale(8, 64, "const") == 8.0


# ---- 첫 기울기 --------------------------------------------------------------
def test_first_gradient_only_reaches_B():
    L = make_layer()
    x, tgt = rand(7, 48, seed=3), rand(7, 40, seed=4)
    gA, gB, delta = M.first_grads(L, x, tgt)
    assert gA.abs().max() == 0  # B = 0이므로 A로 가는 기울기는 정확히 0
    assert gB.abs().max() > 1e-3
    assert torch.allclose(gB, M.grad_B_formula(L, x, delta), atol=1e-12)


def test_grad_A_nonzero_once_B_nonzero_and_matches_formula():
    L = make_layer()
    set_B(L)
    x, tgt = rand(7, 48, seed=3), rand(7, 40, seed=4)
    gA, gB, delta = M.first_grads(L, x, tgt)
    assert torch.allclose(gA, L.s * L.B.detach().T @ delta.T @ x, atol=1e-11)
    assert gA.abs().max() > 1e-3


def test_sgd_one_step_output_change_exact_formula():
    L = make_layer(r=8, alpha=8.0)
    x, tgt = rand(5, 48, seed=3), rand(5, 40, seed=4)
    _, _, delta = M.first_grads(L, x, tgt)
    eta = 0.01
    x_eval = rand(3, 48, seed=5)
    dh = M.one_step_output_change_sgd(L, x, delta, eta, x_eval)
    # 닫힌 식: dh_m = -eta s^2 sum_n delta_n (A x_n)^T (A x_m)
    Ax, Ae = x @ L.A.detach().T, x_eval @ L.A.detach().T
    ref = -eta * L.s ** 2 * (Ae @ Ax.T) @ delta
    assert torch.allclose(dh, ref, atol=1e-12)
    # 실제로 B를 갱신한 출력과 같다
    with torch.no_grad():
        L.B -= eta * M.grad_B_formula(L, x, delta)
    assert torch.allclose(L.forward(x_eval) - (x_eval @ L.W0.T + L.bias), dh, atol=1e-12)
    # 한 스텝으로 손실이 줄어든다(충분히 작은 eta)
    assert (0.5 * (L.forward(x) - tgt).pow(2).sum()) < 0.5 * ((x @ L.W0.T + L.bias) - tgt).pow(2).sum()


def _single_step(mode, r, kind, d_in=256, d_out=64):
    L = M.LoRALinear(rand(d_out, d_in, seed=1), r=r, alpha=8.0, mode=mode, generator=gen(7))
    x, tgt = rand(1, d_in, seed=3), rand(1, d_out, seed=4)
    _, _, delta = M.first_grads(L, x, tgt)
    f = M.one_step_output_change_sgd if kind == "sgd" else M.one_step_output_change_adam
    dh = f(L, x, delta, 1e-2, x)
    return L, x, delta, dh


def test_first_step_size_depends_on_scaling_and_optimizer():
    """SGD: |dh| = eta s^2 |Ax|^2 |delta| (정확). |Ax|^2 ~ r sigma^2 |x|^2이므로 s = alpha/r이면 1/r, alpha/sqrt(r)이면 r에 무관.
    Adam 첫 스텝(부호): |dh| = eta s sqrt(d_out) sum|Ax| ~ eta s r ...이므로 s = alpha/r이면 r에 무관."""
    res = {}
    for mode in ("alpha_over_r", "alpha_over_sqrt_r", "const"):
        for kind in ("sgd", "adam"):
            res[(mode, kind)] = [_single_step(mode, r, kind)[3].norm().item() for r in (32, 64, 128, 256)]
    # 정확한 식 확인
    L, x, delta, dh = _single_step("alpha_over_r", 64, "sgd")
    Ax2 = (x @ L.A.detach().T).pow(2).sum().item()
    assert math.isclose(dh.norm().item(), 1e-2 * L.s ** 2 * Ax2 * delta.norm().item(), rel_tol=1e-10)
    L, x, delta, dh = _single_step("alpha_over_r", 64, "adam")
    sabs = (x @ L.A.detach().T).abs().sum().item()
    assert math.isclose(dh.norm().item(), 1e-2 * L.s * math.sqrt(64) * sabs, rel_tol=1e-10)

    def spread(v):
        return max(v) / min(v)

    # r이 8배(32 -> 256) 커질 때: 무관(변동 1.5배 이내) 대 비례(이상값 8배, 무작위 A의 변동을 감안해 5배 이상)
    assert spread(res[("alpha_over_sqrt_r", "sgd")]) < 1.5
    assert spread(res[("alpha_over_r", "adam")]) < 1.5
    assert res[("alpha_over_r", "sgd")][0] / res[("alpha_over_r", "sgd")][3] > 5  # 1/r
    assert res[("const", "adam")][3] / res[("const", "adam")][0] > 5  # r에 비례
    assert res[("const", "sgd")][3] / res[("const", "sgd")][0] > 5  # s^2 r = alpha^2 r이라 r에 비례(이상값 8배)
    assert res[("alpha_over_r", "adam")][3] / res[("alpha_over_r", "adam")][0] == pytest.approx(1.0, abs=0.5)


# ---- 부분공간 유사도 (식 4) -------------------------------------------------
def test_phi_basic_properties():
    A64 = rand(16, 128, seed=1)
    A8 = A64[:8].clone()  # 행 공간이 포함됨
    U64, U8 = M.right_singular(A64), M.right_singular(A8)
    assert M.phi(U8, U8, 8, 8).item() == pytest.approx(1.0, abs=1e-12)
    assert M.phi(U8, U64, 8, 16).item() == pytest.approx(1.0, abs=1e-12)  # 8차원이 16차원에 포함
    P = M.phi_matrix(U8, U64)
    assert P.min() >= -1e-12 and P.max() <= 1 + 1e-12
    assert torch.allclose(M.phi_matrix(U64, U8).T, P, atol=1e-12)  # phi(A,B,i,j) = phi(B,A,j,i)
    # 직교 부분공간이면 0
    E = torch.eye(10, dtype=DT)
    assert M.phi(E[:, :3], E[:, 3:7], 3, 4).item() == 0.0


def test_phi_is_gauge_dependent_except_for_full_rank_index():
    """(B, A) -> (B G^-1, G A)는 delta_W를 바꾸지 않지만 A의 특이벡터 순서는 바뀐다: i = j = r일 때만 불변."""
    r, k, d = 6, 64, 50
    A, B = rand(r, k, seed=1), rand(d, r, seed=2)
    G = rand(r, r, seed=3) + 3 * torch.eye(r, dtype=DT)
    A2, B2 = G @ A, B @ torch.linalg.inv(G)
    assert torch.allclose(B @ A, B2 @ A2, atol=1e-10)
    U1, U2 = M.right_singular(A), M.right_singular(A2)
    assert M.phi(U1, U2, r, r).item() == pytest.approx(1.0, abs=1e-10)
    assert M.phi(U1, U2, 1, 1).item() < 0.99  # 같은 delta_W인데 상위 1방향이 다르다
    # B가 열 전랭크이면 행 공간(BA) = 행 공간(A)
    Ud = M.right_singular(B @ A)[:, :r]
    assert M.phi(U1, Ud, r, r).item() == pytest.approx(1.0, abs=1e-10)


def test_left_singular_vectors_of_A_cannot_compare_ranks():
    """부록 G의 '왼쪽 특이'를 A (r x k)에 적용하면 r x r이라 r = 8과 64를 비교할 수 없다. 7.2절의 오른쪽 특이벡터가 맞다."""
    U8, _, _ = torch.linalg.svd(rand(8, 100, seed=1), full_matrices=False)
    U64, _, _ = torch.linalg.svd(rand(64, 100, seed=2), full_matrices=False)
    assert U8.shape == (8, 8) and U64.shape == (64, 64)
    assert M.right_singular(rand(8, 100, seed=1)).shape == (100, 8)


@pytest.mark.parametrize("d,i,j", [(4, 1, 2), (4, 2, 2), (4, 3, 1), (5, 2, 3)])
def test_random_baseline_max_ij_over_d_exact_group_average(d, i, j):
    """전수 평균(부호 있는 순열군 전체, 표본 추출 없음)이 max(i, j)/d와 정확히 같다."""
    got = M.exact_mean_phi_over_group(i, j, d)
    assert got == pytest.approx(M.phi_random_baseline(i, j, d), abs=1e-12)


def test_random_gaussian_phi_near_baseline_in_high_dim():
    d = 512
    U1, U2 = M.right_singular(rand(16, d, seed=1)), M.right_singular(rand(16, d, seed=2))
    P = M.phi_matrix(U1, U2)
    base = torch.tensor([[M.phi_random_baseline(i, j, d) for j in range(1, 17)] for i in range(1, 17)], dtype=DT)
    assert P.mean() < 3 * base.mean() and P.mean() > base.mean() / 3


# ---- 사영 노름과 증폭 (표 7) ------------------------------------------------
def test_amplification_numerator_is_frobenius_norm_of_dW():
    W = rand(60, 70, seed=1)
    dW = rand(60, 5, seed=2) @ rand(5, 70, seed=3)
    U, _, V = M.top_r_singular(dW, 5)
    assert torch.allclose(M.projection_norm(dW, U, V), dW.norm(), atol=1e-10)  # rank <= r이면 ||U^T dW V|| = ||dW||
    amp = M.amplification(W, dW, 5)
    assert amp == pytest.approx((dW.norm() / M.projection_norm(W, U, V)).item())


def test_random_subspace_projection_expectation_exact_enumeration():
    """E||U^T W V||_F^2 = r^2 ||W||_F^2 / (d k)를 부호 있는 순열군 전수 평균으로 확인(d = k = 3)."""
    d = k = 3
    r = 2
    W = rand(d, k, seed=1)
    U0 = torch.linalg.qr(rand(d, r, seed=2))[0]
    V0 = torch.linalg.qr(rand(k, r, seed=3))[0]
    tot, n = 0.0, 0
    Qs = list(M.signed_permutations(d))
    for Qa in Qs:
        for Qb in Qs:
            tot += (U0.T @ Qa.T @ W @ Qb @ V0).pow(2).sum().item()
            n += 1
    assert tot / n == pytest.approx(r ** 2 * W.pow(2).sum().item() / (d * k), abs=1e-12)


def test_table7_random_column_matches_r_over_d_times_norm():
    d = 12288
    for r, printed in ((4, 0.02), (64, 0.33)):
        expect = r * 61.95 / d  # 무작위 부분공간의 기대 노름(정방, d = k): 0.0202, 0.3227
        assert expect == pytest.approx(printed, abs=0.01)  # 인쇄값은 무작위 한 번의 값이라 0.3%-2% 다름
    # 증폭 계수 산술
    assert 6.91 / 0.32 == pytest.approx(21.6, abs=0.05)
    assert 3.57 / 1.90 == pytest.approx(1.88, abs=0.01)


# ---- 파라미터 수와 메모리 산술 ---------------------------------------------
def test_gpt3_table15_lora_rows():
    rows = {  # (rank 배치) -> 논문 표 15의 # Trainable Parameters (M)
        (("v", 2),): 4.7,
        (("q", 1), ("v", 1)): 4.7,
        (("q", 2), ("v", 2)): 9.4,
        (("q", 1), ("k", 1), ("v", 1), ("o", 1)): 9.4,
        (("q", 4), ("v", 4)): 18.8,
        (("q", 2), ("k", 2), ("v", 2), ("o", 2)): 18.8,
        (("q", 8), ("v", 8)): 37.7,
        (("q", 4), ("k", 4), ("v", 4), ("o", 4)): 37.7,
        (("q", 64), ("v", 64)): 301.9,
        (("q", 64), ("k", 64), ("v", 64), ("o", 64)): 603.8,
    }
    for cfg, printed in rows.items():
        got = M.lora_params_gpt3(dict(cfg)) / 1e6
        # 논문은 반올림이 아니라 내림으로 적었다(18.874 -> 18.8, 301.99 -> 301.9). 603.8만 내림과도 0.18M 다르다
        assert math.floor(got * 10) / 10 == printed or printed == 603.8, (cfg, got)
        assert abs(got - printed) < 0.2
    # 표 5의 18M 예산(r = 8 한 종류, r = 4 두 종류, r = 2 네 종류)
    assert (M.lora_params_gpt3({"q": 8}) == M.lora_params_gpt3({"q": 4, "v": 4}) == M.lora_params_gpt3(
        {"q": 2, "k": 2, "v": 2, "o": 2}) == 18_874_368)


def test_adapter_h_rows():
    d = 12288
    assert round(M.adapter_h_params(d, 1, 192) / 1e6, 1) == 7.1
    assert round(M.adapter_h_params(d, 64, 192) / 1e6, 1) == 304.4
    assert round(M.adapter_h_params(d, 8, 192) / 1e6, 1) == 40.1


def test_ten_thousand_fold_claim():
    p = M.lora_params_gpt3({"q": 4, "v": 4})
    assert p == 18_874_368
    fp16_mb = p * 2 / 1e6
    assert fp16_mb == pytest.approx(37.7, abs=0.05)  # 논문 '약 35MB'
    assert p * 2 / 2 ** 20 == pytest.approx(36.0, abs=0.1)  # MiB 환산 약 36
    ratio = 350e9 / (p * 2)
    assert 9000 < ratio < 9500  # '10,000x'는 35MB로 반올림한 값
    assert 175_255.8e6 / 4_718_592 > 37000  # r = 1(4.7M)이면 3.7만 배


def test_gpt3_parameter_count_and_lora_fraction():
    n = M.gpt3_param_count()
    assert n == pytest.approx(174.6e9, rel=0.003)
    assert abs(n - 175_255.8e6) / 175_255.8e6 < 0.005
    assert M.lora_params_gpt3({"q": 4, "v": 4}) / 175e9 == pytest.approx(1.08e-4, rel=0.01)  # 0.01%


def test_memory_accounting_is_not_fixed_by_the_paper():
    full = 1.2e12
    lora = 350e9
    assert full / lora == pytest.approx(3.43, abs=0.01)  # '3배'가 아니라 3.4배
    params = 175.2558e9
    for b, want in ((4, 0.70e12), (8, 1.40e12), (12, 2.10e12), (16, 2.80e12)):
        assert params * b == pytest.approx(want, rel=0.01)
    assert M.full_ft_bytes_per_param() == 12
    assert full / params == pytest.approx(6.85, abs=0.02)  # 1.2TB는 파라미터당 약 6.85바이트


def test_training_speedup_footnote():
    r = M.throughput_speedup(32.5, 43.1)
    assert r["time_reduction"] == pytest.approx(0.246, abs=0.001)  # '25% 빠름'은 토큰당 시간 감소율
    assert r["throughput_gain"] == pytest.approx(0.326, abs=0.001)


def test_consistent_with_qlora_folder_numbers():
    assert M.llama7b_lora_params(64, "all") == 159_907_840
    assert M.llama7b_lora_params(8, "qv") / 6.738e9 == pytest.approx(0.00062, rel=0.02)


def test_attention_trainable_count():
    att = M.MiniAttention(d_model=32, n_heads=4, r=3)
    assert att.n_trainable() == 2 * M.lora_params_matrix(32, 32, 3) == 4 * 32 * 3


def test_wilson_sanity():
    lo, hi = M.wilson(734, 1000)
    assert lo < 0.734 < hi and hi - lo < 0.06
