"""Gated DeltaNet-2 (arXiv:2605.22791) 식 유도 검산, 공식 코드 정적 대조의 수치 확인, 표 재계산.

작은 무작위 텐서(차원 <= 128, 길이 <= 512, float64가 기본, float32는 과수 점검 한 곳)와 논문 표 수치만 쓴다.
학습, 모델 추론, 합성 시뮬레이션, 가중치 다운로드 없음. 시드 고정, CPU. 결과는 gdn2_checks_results.json.

실행: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -I analysis/gdn2_checks.py   (numpy, scipy)

공식 코드(repo/)의 Triton 커널은 실행하지 않는다. 코드의 beta_guard 수식은 읽어서 numpy로 옮겨 적은 것이다(V5).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "gdn2_checks_results.json"
RES = {}


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------------------
# 기본 구성: 순환식(식 9, 10), 청크식(식 18-25, 부록 A)
# --------------------------------------------------------------------------------------
def make_inputs(seed, L, dk, dv, dtype=np.float64, b_max=1.0, g_scale=1.0):
    """공식 코드의 초기화 분포를 흉내 낸 입력. 한 head.
    g = -exp(a) * softplus(f + dt_bias), a = log U(1, 16), dt = exp(U(ln 1e-3, ln 1e-1)) (gdn2.py)."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((L, dk))
    k = rng.standard_normal((L, dk))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    v = rng.standard_normal((L, dv))
    a = math.log(rng.uniform(1, 16))
    dt = np.exp(rng.uniform(math.log(1e-3), math.log(1e-1), size=dk)).clip(min=1e-4)
    inv_dt = dt + np.log(-np.expm1(-dt))
    f = 0.3 * rng.standard_normal((L, dk))
    g = -g_scale * math.exp(a) * softplus(f + inv_dt)
    b = b_max * sigmoid(rng.standard_normal((L, dk)))
    w = sigmoid(rng.standard_normal((L, dv)))
    S0 = 0.1 * rng.standard_normal((dk, dv))
    return [x.astype(dtype) for x in (q, k, v, g, b, w, S0)]


def recurrent_eq9(q, k, v, g, b, w, S0):
    """식 (9): S_bar = D S, r = S_bar^T e, S = S_bar + k (z - r)^T, o = S^T q."""
    S = S0.copy()
    O = np.zeros((q.shape[0], v.shape[1]), dtype=q.dtype)
    for t in range(q.shape[0]):
        Sbar = np.exp(g[t])[:, None] * S
        e = b[t] * k[t]
        z = w[t] * v[t]
        r = Sbar.T @ e
        S = Sbar + np.outer(k[t], z - r)
        O[t] = S.T @ q[t]
    return O, S


def recurrent_eq10(q, k, v, g, b, w, S0):
    """식 (10): S = (I - k (b*k)^T) D S + k (w*v)^T. 행렬 곱으로 그대로 쓴다."""
    dk = k.shape[1]
    S = S0.copy()
    O = np.zeros((q.shape[0], v.shape[1]), dtype=q.dtype)
    for t in range(q.shape[0]):
        M = np.eye(dk) - np.outer(k[t], b[t] * k[t])
        S = M @ (np.exp(g[t])[:, None] * S) + np.outer(k[t], w[t] * v[t])
        O[t] = S.T @ q[t]
    return O, S


def chunk_literal(q, k, v, g, b, w, S0, C):
    """논문 식 (18)-(25), (34), (35) 그대로. gamma^{-1}를 직접 만든다."""
    L, dk = k.shape
    S = S0.copy()
    outs = []
    for s in range(0, L, C):
        sl = slice(s, min(s + C, L))
        Kc, Qc, Vc, Gc, Bc, Wc = k[sl], q[sl], v[sl], g[sl], b[sl], w[sl]
        c = Kc.shape[0]
        gam = np.exp(np.cumsum(Gc, axis=0))
        Kbar = Kc / gam
        Ebar = gam * (Bc * Kc)
        Z = Wc * Vc
        T = np.tril(Ebar @ Kbar.T, -1)
        A = np.linalg.inv(np.eye(c) + T)
        Y, U = A @ Ebar, A @ Z
        Qg = gam * Qc
        Aqk = np.tril(Qg @ Kbar.T)
        Ktail = (gam[-1] / gam) * Kc
        R = U - Y @ S
        outs.append(Qg @ S + Aqk @ R)
        S = gam[-1][:, None] * S + Ktail.T @ R
    return np.concatenate(outs), S


def chunk_relative(q, k, v, g, b, w, S0, C, dtype=None):
    """공식 커널이 하는 방식: gamma^{-1} 대신 상대 감쇠 exp(G_r - G_s) (r >= s, 항상 <= 1)로 T, Aqk를 만든다
    (chunk_gdn2.py, chunk_gdn2_fwd_kernel_intra_token_parallel의 exp2(b_g - b_gj))."""
    L, dk = k.shape
    S = S0.copy()
    outs = []
    for s in range(0, L, C):
        sl = slice(s, min(s + C, L))
        Kc, Qc, Vc, Gc, Bc, Wc = k[sl], q[sl], v[sl], g[sl], b[sl], w[sl]
        c = Kc.shape[0]
        G = np.cumsum(Gc, axis=0)
        gam = np.exp(G)
        rel = np.exp(np.minimum(G[:, None, :] - G[None, :, :], 0.0))  # [r, s, dk], r>=s에서만 쓴다
        T = np.tril(np.einsum("rd,rsd,sd->rs", Bc * Kc, rel, Kc), -1)
        Aqk = np.tril(np.einsum("rd,rsd,sd->rs", Qc, rel, Kc))
        A = np.linalg.inv(np.eye(c) + T)
        Ebar = gam * (Bc * Kc)
        Y, U = A @ Ebar, A @ (Wc * Vc)
        Qg = gam * Qc
        Ktail = np.exp(G[-1] - G) * Kc
        R = U - Y @ S
        outs.append(Qg @ S + Aqk @ R)
        S = gam[-1][:, None] * S + Ktail.T @ R
    return np.concatenate(outs), S


def kda_recurrent(q, k, v, g, beta, S0):
    """식 (7) KDA를 독립적으로 구현: S = (I - beta k k^T) D S + beta k v^T."""
    S = S0.copy()
    O = []
    for t in range(q.shape[0]):
        D = np.exp(g[t])[:, None]
        S = (np.eye(k.shape[1]) - beta[t] * np.outer(k[t], k[t])) @ (D * S) + beta[t] * np.outer(k[t], v[t])
        O.append(S.T @ q[t])
    return np.array(O), S


def gdn_recurrent(q, k, v, alpha, beta, S0):
    """식 (6) Gated DeltaNet: S = alpha (I - beta k k^T) S + beta k v^T."""
    S = S0.copy()
    O = []
    for t in range(q.shape[0]):
        S = alpha[t] * (np.eye(k.shape[1]) - beta[t] * np.outer(k[t], k[t])) @ S + beta[t] * np.outer(k[t], v[t])
        O.append(S.T @ q[t])
    return np.array(O), S


def maxerr(a, b):
    return float(np.max(np.abs(a - b)))


# --------------------------------------------------------------------------------------
# V1. 식 (9) = (10), 식 (13)-(15) 국소 최적화, 식 (17) 잔차
# --------------------------------------------------------------------------------------
def v1():
    q, k, v, g, b, w, S0 = make_inputs(1, 64, 32, 24)
    O9, S9 = recurrent_eq9(q, k, v, g, b, w, S0)
    O10, S10 = recurrent_eq10(q, k, v, g, b, w, S0)
    r = {"eq9_vs_eq10_max_err_out": maxerr(O9, O10), "eq9_vs_eq10_max_err_state": maxerr(S9, S10)}

    # 식 (13)-(15): L(S) = ||S - Sbar||_F^2 - 2 <S^T k, z - Sbar^T e>. 기울기와 극소.
    rng = np.random.default_rng(11)
    dk, dv = 16, 12
    kk = rng.standard_normal(dk); kk /= np.linalg.norm(kk)
    bb, ww = sigmoid(rng.standard_normal(dk)), sigmoid(rng.standard_normal(dv))
    vv = rng.standard_normal(dv)
    Sprev = rng.standard_normal((dk, dv))
    gg = -rng.uniform(0, 1, dk)
    Sbar = np.exp(gg)[:, None] * Sprev
    e, z = bb * kk, ww * vv

    def Lfun(S):
        return float(np.sum((S - Sbar) ** 2) - 2 * (S.T @ kk) @ (z - Sbar.T @ e))

    S_star = Sbar + np.outer(kk, z - Sbar.T @ e)  # 식 (15)
    grad = 2 * (S_star - Sbar) - 2 * np.outer(kk, z - Sbar.T @ e)  # 식 (14)
    # 유한 차분으로 식 (14) 자체도 확인
    eps = 1e-6
    num = np.zeros_like(Sbar)
    for i in range(dk):
        for j in range(dv):
            Sp, Sm = S_star.copy(), S_star.copy()
            Sp[i, j] += eps; Sm[i, j] -= eps
            num[i, j] = (Lfun(Sp) - Lfun(Sm)) / (2 * eps)
    perturb_ok = all(Lfun(S_star + 0.1 * rng.standard_normal((dk, dv))) > Lfun(S_star) for _ in range(200))
    r["eq14_grad_at_eq15_max_abs"] = float(np.max(np.abs(grad)))
    r["eq14_fd_vs_analytic_at_Sstar_max_abs"] = float(np.max(np.abs(num)))
    r["eq13_hessian"] = "2*I (L은 S에 대해 순볼록 2차식이라 극소가 유일)"
    r["eq15_is_strict_min_over_200_perturbations"] = bool(perturb_ok)

    # 식 (17): z - Sbar^T e = w*v - (D S)^T (b*k)
    r["eq17_residual_max_err"] = float(np.max(np.abs((z - Sbar.T @ e) - (ww * vv - (Sbar.T @ (bb * kk))))))
    # 식 (10)의 행렬이 식 (9)와 같은 한 걸음 사상인지(위 O9 = O10의 한 걸음 버전)
    M = np.eye(dk) - np.outer(kk, bb * kk)
    S10_step = M @ Sbar + np.outer(kk, ww * vv)
    r["eq10_one_step_vs_eq15_max_err"] = maxerr(S10_step, S_star)
    return r


# --------------------------------------------------------------------------------------
# V2. 순환식 = 청크식
# --------------------------------------------------------------------------------------
def v2():
    res = {}
    cases = [  # (seed, L, dk, dv, C, b_max, 설명)
        (2, 128, 32, 32, 16, 1.0, "dk=dv=32, L=128, C=16"),
        (3, 128, 24, 40, 64, 1.0, "dk!=dv (24, 40), C=64"),
        (4, 512, 64, 64, 64, 1.0, "d=64, L=512, C=64 (공식 커널 청크 크기)"),
        (5, 100, 32, 32, 7, 1.0, "L이 C의 배수가 아님(마지막 청크가 짧음)"),
        (6, 96, 32, 32, 96, 1.0, "C = L (청크 한 개)"),
        (7, 64, 32, 32, 1, 1.0, "C = 1 (퇴화)"),
        (8, 256, 64, 64, 64, 2.0, "erase 범위 [0, 2] (negative eigenvalue 변형)"),
    ]
    rows = []
    for seed, L, dk, dv, C, bmax, desc in cases:
        q, k, v, g, b, w, S0 = make_inputs(seed, L, dk, dv, b_max=bmax)
        O, S = recurrent_eq9(q, k, v, g, b, w, S0)
        O1, S1 = chunk_literal(q, k, v, g, b, w, S0, C)
        O2, S2 = chunk_relative(q, k, v, g, b, w, S0, C)
        rows.append({"case": desc, "literal_out_err": maxerr(O, O1), "literal_state_err": maxerr(S, S1),
                     "relative_out_err": maxerr(O, O2), "relative_state_err": maxerr(S, S2),
                     "min_gamma_in_chunk": float(np.exp(np.cumsum(g[:C], axis=0)).min())})
    res["cases"] = rows

    # 식 (37): 청크 안 임의 접두 r에서 정규화 상태 S_hat_r = S0 + Kbar_{<=r}^T R_{<=r}
    q, k, v, g, b, w, S0 = make_inputs(9, 32, 16, 16)
    C = 32
    gam = np.exp(np.cumsum(g, axis=0))
    Kbar, Ebar, Z = k / gam, gam * (b * k), w * v
    T = np.tril(Ebar @ Kbar.T, -1)
    A = np.linalg.inv(np.eye(C) + T)
    R = A @ Z - A @ Ebar @ S0
    S = S0.copy(); worst = 0.0
    for r in range(C):
        S = np.exp(g[r])[:, None] * S
        S = S - np.outer(k[r], (b[r] * k[r]) @ S) + np.outer(k[r], w[r] * v[r])
        Shat = S0 + Kbar[: r + 1].T @ R[: r + 1]
        worst = max(worst, maxerr(S, gam[r][:, None] * Shat))
    res["eq37_prefix_state_max_err"] = worst

    # 식 (46)(47): 행 점화식과 같은 삼각 시스템
    Y = A @ Ebar
    Yrow = np.zeros_like(Y)
    for r in range(C):
        Yrow[r] = Ebar[r] - sum((Ebar[r] @ Kbar[s]) * Yrow[s] for s in range(r))
    res["eq46_row_recurrence_vs_inverse_max_err"] = maxerr(Y, Yrow)

    # float32 과수 점검: gamma^{-1}를 직접 만드는 literal 형식은 청크(64) 안의 누적 감쇠가 e^-88을 넘으면 넘친다.
    q, k, v, g, b, w, S0 = make_inputs(10, 64, 32, 32, g_scale=1.0)
    ref64, _ = recurrent_eq9(q, k, v, g, b, w, S0)
    stress = []
    for scale in (1.0, 5.0, 20.0, 60.0):
        gs = g * scale
        Oref, _ = recurrent_eq9(q, k, v, gs, b, w, S0)
        f32 = [x.astype(np.float32) for x in (q, k, v, gs, b, w, S0)]
        with np.errstate(all="ignore"):
            Ol, _ = chunk_literal(*f32, 64)
            Orl, _ = chunk_relative(*f32, 64)
        cum = float((-np.cumsum(gs, axis=0)[-1]).max())
        stress.append({"g_scale": scale, "max_channel_cumulative_neg_log_decay_64tok": cum,
                       "literal_f32_finite": bool(np.all(np.isfinite(Ol))),
                       "literal_f32_max_err": float(np.max(np.abs(Ol - Oref))) if np.all(np.isfinite(Ol)) else None,
                       "relative_f32_finite": bool(np.all(np.isfinite(Orl))),
                       "relative_f32_max_err": float(np.max(np.abs(Orl - Oref)))})
    res["float32_stress"] = stress
    res["init_worst_case_cumulative_neg_log_decay_64tok"] = 16.0 * 0.1 * 64  # exp(a) <= 16, dt <= 0.1 (gdn2.py 초기화)
    res["float32_overflow_threshold_note"] = "float32 exp 상한 약 e^88.7. 청크 64개 토큰의 누적 -G가 88을 넘으면 gamma^{-1}가 inf (평균 토큰당 감쇠 로그 1.39 이상)"
    return res


# --------------------------------------------------------------------------------------
# V3. 묶기 환원: GDN-2(b=beta 1, w=beta 1) = KDA, + 스칼라 감쇠 = Gated DeltaNet. 식 (48)
# --------------------------------------------------------------------------------------
def v3():
    L, dk, dv = 96, 32, 32
    q, k, v, g, b, w, S0 = make_inputs(21, L, dk, dv)
    beta = sigmoid(np.random.default_rng(22).standard_normal(L))
    ones_k, ones_v = np.ones((L, dk)), np.ones((L, dv))
    O_g, S_g = recurrent_eq9(q, k, v, g, beta[:, None] * ones_k, beta[:, None] * ones_v, S0)
    O_k, S_k = kda_recurrent(q, k, v, g, beta, S0)
    r = {"gdn2_tied_vs_kda_out": maxerr(O_g, O_k), "gdn2_tied_vs_kda_state": maxerr(S_g, S_k)}
    alpha = np.exp(g[:, 0])
    g_sc = np.log(alpha)[:, None] * ones_k
    O_g2, S_g2 = recurrent_eq9(q, k, v, g_sc, beta[:, None] * ones_k, beta[:, None] * ones_v, S0)
    O_n, S_n = gdn_recurrent(q, k, v, alpha, beta, S0)
    r["gdn2_tied_and_scalar_decay_vs_gated_deltanet_out"] = maxerr(O_g2, O_n)
    r["gdn2_tied_and_scalar_decay_vs_gated_deltanet_state"] = maxerr(S_g2, S_n)
    # 묶인 경우 청크식도 그대로
    Oc, Sc = chunk_relative(q, k, v, g, beta[:, None] * ones_k, beta[:, None] * ones_v, S0, 32)
    r["tied_chunk_vs_kda_out"] = maxerr(Oc, O_k)
    # 식 (48): 스칼라 감쇠와 묶은 베타에서 Ebar = beta * gamma^2 * Kbar
    gam = np.exp(np.cumsum(g_sc, axis=0)[:32])
    Kbar = k[:32] / gam
    Ebar = gam * (beta[:32, None] * ones_k[:32] * k[:32])
    r["eq48_Ebar_equals_beta_gamma2_Kbar_max_err"] = maxerr(Ebar, beta[:32, None] * gam**2 * Kbar)
    # 묶기가 아닌 경우: b 또는 w가 채널마다 다르면 KDA와 달라짐(음성 대조)
    O_diff, _ = recurrent_eq9(q, k, v, g, b, w, S0)
    r["untied_differs_from_kda_by"] = maxerr(O_diff, O_k)
    return r


# --------------------------------------------------------------------------------------
# V4. 한 걸음 전이 행렬 I - k (b*k)^T의 특이값 (논문이 다루지 않은 점)
# --------------------------------------------------------------------------------------
def sigma1_closed(a, nu):
    """||k|| = 1일 때 I - k e^T의 최대 특이값. 두 비자명 특이값은 s1^2 + s2^2 = 2 - 2a + nu, s1 s2 = |1 - a|.
    a <= 1이면 s1 - s2 = sqrt(nu)이고 s1 = (sqrt(nu) + sqrt(nu + 4(1 - a))) / 2."""
    s, p = 2 - 2 * a + nu, abs(1 - a)
    return 0.5 * (math.sqrt(max(s + 2 * p, 0.0)) + math.sqrt(max(s - 2 * p, 0.0)))


def v4():
    rng = np.random.default_rng(31)
    d = 64
    errs, below = [], 0
    n_cases = 500
    for _ in range(n_cases):
        k = rng.standard_normal(d); k /= np.linalg.norm(k)
        b = rng.uniform(0, 2, d) if rng.random() < 0.3 else rng.uniform(0, 1, d)
        e = b * k
        sv = np.linalg.svd(np.eye(d) - np.outer(k, e), compute_uv=False)
        a, nu = float(np.sum(b * k * k)), float(np.sum(b * b * k * k))
        errs.append(abs(sv[0] - sigma1_closed(a, nu)))
        # sigma2 = |1-a| / sigma1이고 나머지 d-2개는 1
        below += int(abs(sv[-1] - abs(1 - a) / sv[0]) < 1e-9 and np.allclose(sv[1:-1], 1.0, atol=1e-9))
    r = {"sigma1_closed_form_max_err_over_500": float(max(errs)),
         "sigma_structure_ok_count_of_500": below,
         "formula": "비자명 특이값 둘: s1^2 + s2^2 = 2 - 2a + nu, s1*s2 = |1-a|, 나머지 d-2개는 1 (a = sum b k^2, nu = sum b^2 k^2, ||k|| = 1). a <= 1이면 s1 - s2 = sqrt(nu)",
         "sigma1_le_1_iff": "nu <= a^2 (코시-슈바르츠로 nu >= a^2이므로 b가 k의 지지 위에서 상수일 때만 등호)"}

    # 묶인 경우: b = beta 1이면 sigma1 = 1 (beta in [0, 2])
    k = rng.standard_normal(d); k /= np.linalg.norm(k)
    r["tied_sigma1_beta_grid_max"] = max(
        float(np.linalg.svd(np.eye(d) - beta * np.outer(k, k), compute_uv=False)[0]) for beta in np.linspace(0, 2, 21))
    # 고유값: I - k e^T의 고유값은 1 (d-1개)과 1 - a (비대칭이라 특이값과 다름)
    b = rng.uniform(0, 1, d)
    ev = np.sort(np.linalg.eigvals(np.eye(d) - np.outer(k, b * k)).real)
    r["eigs_are_1_and_1_minus_a_max_err"] = float(max(abs(ev[-1] - 1), abs(ev[0] - (1 - float(np.sum(b * k * k))))))

    # 최악의 경우: b in {0,1}로 k의 질량 m을 고르는 경우. sigma1(m) = (sqrt(m) + sqrt(4 - 3m)) / 2, m = 1/3에서 최대 2/sqrt(3)
    ms = np.linspace(0, 1, 100001)
    s = 0.5 * (np.sqrt(ms) + np.sqrt(4 - 3 * ms))
    r["worst_case_b01_sigma1_max"] = float(s.max())
    r["worst_case_m_at_max"] = float(ms[s.argmax()])
    r["two_over_sqrt3"] = 2 / math.sqrt(3)
    # 구체 예: d = 3, k = (1,1,1)/sqrt3, b = (1,0,0)
    k3 = np.ones(3) / math.sqrt(3)
    M3 = np.eye(3) - np.outer(k3, np.array([1, 0, 0]) * k3)
    r["example_d3_k_uniform_b_e1_sigma1"] = float(np.linalg.svd(M3, compute_uv=False)[0])
    # 임의 b in [0,1]^d에서 sigma1이 2/sqrt(3)를 넘지 않는지: 좌표 상승법(고정 시드 20회 재시작)
    best = 0.0
    for _ in range(20):
        k = rng.standard_normal(32); k /= np.linalg.norm(k)
        b = rng.uniform(0, 1, 32)
        for _ in range(60):
            for i in range(32):
                cands = []
                for val in (0.0, 1.0):
                    bb = b.copy(); bb[i] = val
                    cands.append((sigma1_closed(float(np.sum(bb * k * k)), float(np.sum(bb * bb * k * k))), val))
                b[i] = max(cands)[1]
        best = max(best, sigma1_closed(float(np.sum(b * k * k)), float(np.sum(b * b * k * k))))
    r["coordinate_ascent_best_sigma1_over_20_starts_d32"] = best
    return r


# --------------------------------------------------------------------------------------
# V5. 공식 코드 beta_guard 수식 옮겨 적기 (chunk_gdn2.py, _gdn2_beta_guard_fwd_kernel)
# --------------------------------------------------------------------------------------
GUARD_MARGIN = 1.0 / 32


def guard_row(k, b, g):
    """커널 한 행(한 토큰, 한 head)의 수식. 반환: (b_effective, unsafe, r2, r2_crit).

    출처: NVlabs/GatedDeltaNet-2의 chunk_gdn2.py `_gdn2_beta_guard_fwd_kernel`(NVIDIA Source Code License-NC)이 서술하는
    수식을 읽고 numpy로 직접 다시 쓴 것이다(약 15줄). 코드 자체는 포함하지 않는다.
    """
    n = float(np.sum(k * k))
    a = float(np.sum(b * k * k))
    nu = float(np.sum(b * b * k * k))
    r2 = max(n * nu - a * a, 0.0)
    gmax = float(np.max(g))
    c2 = math.exp(-2.0 * gmax)
    r2_crit = max((c2 - 1.0) * (1.0 - ((1.0 - a) ** 2) / c2), 0.0)
    unsafe = n > 1e-20 and r2 > r2_crit
    if not unsafe:
        return b.copy(), False, r2, r2_crit
    mu = a / max(n, 1e-20)
    eta = min(max(math.sqrt((1.0 - GUARD_MARGIN) * r2_crit / max(r2, 1e-30)), 0.0), 1.0)
    return mu + eta * (b - mu), True, r2, r2_crit


def v5():
    rng = np.random.default_rng(41)
    d = 64
    n_rows = 2000
    disagree = 0
    unsafe_n = 0
    after_unsafe_viol_norm = 0
    before_viol_norm = 0
    after_viol_norm = 0
    max_after_over_bound = 0.0
    c_le = 0
    for i in range(n_rows):
        k = rng.standard_normal(d); k /= np.linalg.norm(k)
        # 채널 대비가 큰 b와 다양한 감쇠: 감쇠 강도는 토큰마다 다르게(g_max in [-2, 0))
        b = np.where(rng.random(d) < 0.5, rng.uniform(0.0, 0.2, d), rng.uniform(0.8, 1.0, d))
        gscale = 10 ** rng.uniform(-3, 0.3)
        g = -gscale * rng.uniform(0.2, 1.0, d)
        bn, unsafe, r2, r2c = guard_row(k, b, g)
        a, nu = float(np.sum(b * k * k)), float(np.sum(b * b * k * k))
        c = math.exp(-float(np.max(g)))
        # (i) r2 <= r2_crit 인가 <=> sigma1(I - k e^T) <= c 인가 (정확한 조건이라는 유도의 수치 확인)
        s1 = sigma1_closed(a, nu)
        ok_rule = (r2 <= r2c + 1e-12)
        ok_sigma = (s1 <= c + 1e-12)
        if ok_rule != ok_sigma:
            disagree += 1
        # (ii) 가드 전후의 ||(I - k e^T) D||_2 <= 1 여부
        D = np.diag(np.exp(g))
        M0 = (np.eye(d) - np.outer(k, b * k)) @ D
        M1 = (np.eye(d) - np.outer(k, bn * k)) @ D
        n0 = np.linalg.norm(M0, 2); n1 = np.linalg.norm(M1, 2)
        before_viol_norm += int(n0 > 1 + 1e-9)
        after_viol_norm += int(n1 > 1 + 1e-9)
        unsafe_n += int(unsafe)
        if unsafe:
            after_unsafe_viol_norm += int(n1 > 1 + 1e-9)
        max_after_over_bound = max(max_after_over_bound, n1)
        c_le += int(c >= 1)
    r = {
        "rows": n_rows,
        "rule_vs_sigma1_disagreements": disagree,
        "rows_with_expansive_transition_before_guard": before_viol_norm,
        "rows_marked_unsafe": unsafe_n,
        "rows_with_expansive_transition_after_guard": after_viol_norm,
        "max_operator_norm_after_guard": max_after_over_bound,
        "note": "행은 b를 채널 대비가 큰 쪽(0-0.2 또는 0.8-1.0)으로, 감쇠 세기를 10^-3-10^0.3로 고른 고정 시드 입력이다. "
                "비율은 이 입력 분포의 값이며 학습된 모델의 활성률이 아니다.",
    }
    # erase 범위 [0, 2] (allow_neg_eigval=True, 코드는 sigmoid 출력에 2를 곱한 뒤 가드에 넘긴다)
    d2 = {"rows": 2000, "disagree": 0, "viol_before": 0, "viol_after": 0, "unsafe": 0, "max_norm_after": 0.0, "a_gt_1_rows": 0}
    for i in range(2000):
        k = rng.standard_normal(d); k /= np.linalg.norm(k)
        b = 2.0 * np.where(rng.random(d) < 0.5, rng.uniform(0.0, 0.2, d), rng.uniform(0.8, 1.0, d))
        gscale = 10 ** rng.uniform(-3, 0.3)
        g = -gscale * rng.uniform(0.2, 1.0, d)
        bn, unsafe, r2, r2c = guard_row(k, b, g)
        a, nu = float(np.sum(b * k * k)), float(np.sum(b * b * k * k))
        c = math.exp(-float(np.max(g)))
        d2["a_gt_1_rows"] += int(a > 1)
        if (r2 <= r2c + 1e-12) != (sigma1_closed(a, nu) <= c + 1e-12):
            d2["disagree"] += 1
        D = np.diag(np.exp(g))
        n0 = np.linalg.norm((np.eye(d) - np.outer(k, b * k)) @ D, 2)
        n1 = np.linalg.norm((np.eye(d) - np.outer(k, bn * k)) @ D, 2)
        d2["viol_before"] += int(n0 > 1 + 1e-9); d2["viol_after"] += int(n1 > 1 + 1e-9)
        d2["unsafe"] += int(unsafe); d2["max_norm_after"] = max(d2["max_norm_after"], n1)
    r["erase_range_0_2"] = d2

    # 묶인 b(스칼라)는 항상 안전
    k = rng.standard_normal(d); k /= np.linalg.norm(k)
    bb, unsafe, r2, r2c = guard_row(k, 0.7 * np.ones(d), -0.001 * np.ones(d))
    r["tied_scalar_b_unsafe"] = bool(unsafe)
    r["tied_scalar_b_unchanged"] = bool(np.allclose(bb, 0.7))
    return r


# --------------------------------------------------------------------------------------
# V6. 파라미터 수와 상태 크기 산술 (논문 부록 E.1 식 (91)(92), 공식 config.py 주석의 총 파라미터)
# --------------------------------------------------------------------------------------
def gdn2_layer_params(n_embd, H=16, dk=128, dv=128, conv=4):
    key_dim, val_dim = H * dk, H * dv
    p = {}
    p["q,k,v_proj"] = n_embd * key_dim * 2 + n_embd * val_dim
    p["short_conv_q,k,v"] = (key_dim * 2 + val_dim) * conv
    p["f_proj(low-rank)"] = n_embd * dv + dv * key_dim
    p["b_proj"] = n_embd * key_dim
    p["w_proj"] = n_embd * val_dim
    p["A_log+dt_bias"] = H + key_dim
    p["g_proj(low-rank, bias)"] = n_embd * dv + dv * val_dim + val_dim
    p["o_norm"] = dv
    p["o_proj"] = val_dim * n_embd
    return p


def v6():
    r = {}
    r["state_per_layer_gdn_family_Hdkdv"] = 16 * 128 * 128
    r["state_per_layer_mamba2_2dmodel_x64"] = 2 * 2048 * 64
    r["state_over_dmodel_paper_2048"] = 16 * 128 * 128 / 2048
    r["state_over_dmodel_code_n_embd_2304"] = 16 * 128 * 128 / 2304

    def total(cfg, hybrid):
        n, L, inter, V = cfg["n_embd"], cfg["n_layer"], cfg["inter"], 32000
        gl = sum(gdn2_layer_params(n).values())
        attn = n * (cfg["n_head"] * 3 * 128) + n * n  # qkv Linear + proj (bias 없음)
        mlp = 3 * n * inter
        norms = 2 * n
        n_gdn = (L + 1) // 2 if hybrid else L
        n_att = L - n_gdn
        body = n_gdn * (gl + mlp + norms) + n_att * (attn + mlp + norms)
        emb = V * n * 2 + n  # wte + lm_head(비공유) + ln_f
        return body + emb, gl, attn, mlp

    t1, gl, attn, mlp = total({"n_embd": 2304, "n_layer": 18, "inter": 6208, "n_head": 18}, False)
    t2, _, _, _ = total({"n_embd": 2304, "n_layer": 18, "inter": 6784, "n_head": 18}, True)
    emb = 32000 * 2304 * 2 + 2304  # wte + 비공유 lm_head + ln_f
    r["config_gdn2_1.3B_comment_total"] = 1302638112
    r["our_count_gdn2_1.3B_incl_embeddings"] = int(t1)
    r["our_count_gdn2_1.3B_excl_embeddings_lm_head_ln_f"] = int(t1 - emb)
    r["config_swa_gdn2_1.3B_comment_total"] = 1300314384
    r["our_count_swa_gdn2_1.3B_incl_embeddings"] = int(t2)
    r["our_count_swa_gdn2_1.3B_excl_embeddings_lm_head_ln_f"] = int(t2 - emb)
    r["embedding_params_wte_plus_lm_head_plus_lnf"] = emb
    r["gdn2_layer_param_breakdown"] = gdn2_layer_params(2304)
    r["gdn2_layer_params"] = int(gl)
    r["swa_attn_layer_params"] = int(attn)
    r["mlp_params_recurrent_only"] = int(3 * 2304 * 6208)
    r["mlp_params_hybrid"] = int(3 * 2304 * 6784)
    # KDA 대비: beta 스칼라 투영(n -> H) 하나 대신 b_proj와 w_proj 두 개
    extra = 2 * 2304 * 2048 - 2304 * 16
    r["gdn2_extra_params_per_layer_vs_kda_same_dims"] = extra
    r["gdn2_extra_params_18_layers"] = extra * 18
    r["gdn2_extra_over_1.3B_percent"] = 100 * extra * 18 / 1302638112
    r["mlp_intermediate_that_absorbs_extra_per_layer"] = extra / (3 * 2304)
    return r


# --------------------------------------------------------------------------------------
# V7. 논문 표 재계산
# --------------------------------------------------------------------------------------
T2_COLS = ["Wiki", "LMB_ppl", "LMB_acc", "PIQA", "Hella", "Wino", "ARC_e", "ARC_c", "OBQA", "SIQA", "BoolQ", "Avg"]
T2 = {  # 표 2 (recurrent / hybrid)
    "rec": {
        "Mamba-2": [16.79, 12.38, 45.24, 72.58, 55.51, 55.33, 70.68, 35.26, 31.00, 40.63, 60.19, 51.82],
        "Gated DeltaNet": [16.40, 11.89, 49.62, 72.31, 56.50, 56.75, 68.81, 35.15, 30.20, 40.53, 58.78, 52.07],
        "KDA": [16.81, 11.68, 48.13, 72.09, 55.75, 55.72, 70.83, 35.92, 30.40, 40.99, 60.67, 52.28],
        "Mamba-3 SISO": [16.30, 12.99, 45.06, 72.31, 55.58, 56.20, 70.45, 34.56, 31.00, 41.76, 55.90, 51.42],
        "Mamba-3 MIMO": [16.45, 11.66, 47.82, 72.36, 56.49, 55.78, 72.38, 38.07, 30.00, 40.89, 57.74, 52.39],
        "Gated DeltaNet-2": [15.90, 11.41, 48.09, 72.80, 56.84, 57.85, 72.43, 38.23, 31.60, 40.58, 59.54, 53.11],
    },
    "hyb": {
        "Transformer": [19.22, 13.72, 48.32, 70.21, 56.12, 55.85, 69.23, 33.84, 25.00, 39.74, 59.42, 50.86],
        "Mamba-2": [17.46, 11.29, 48.05, 71.47, 57.52, 56.17, 70.50, 34.73, 29.80, 40.35, 59.31, 51.99],
        "Gated DeltaNet": [16.00, 10.82, 48.71, 70.06, 57.50, 56.83, 70.41, 35.15, 30.60, 40.97, 60.00, 52.25],
        "KDA": [16.01, 10.66, 49.21, 71.06, 56.89, 57.77, 71.59, 35.07, 30.00, 40.53, 62.03, 52.68],
        "Mamba-3 SISO": [15.54, 10.65, 49.19, 71.01, 58.75, 57.30, 70.54, 36.35, 32.00, 41.20, 57.86, 52.69],
        "Mamba-3 MIMO": [15.81, 10.92, 49.82, 71.98, 58.19, 57.06, 70.54, 38.48, 29.40, 40.99, 57.98, 52.72],
        "Gated DeltaNet-2": [15.62, 10.43, 50.90, 72.20, 58.46, 58.56, 71.89, 36.69, 33.00, 41.50, 62.57, 53.97],
    },
}
# 벤치마크 문항 수: 원문에 없음. 공개 평가 분할의 표준 크기(우리 기억 기준, lm-eval 관례)이며 가정치다.
N_T2 = {"LMB_acc": 5153, "PIQA": 1838, "Hella": 10042, "Wino": 1267, "ARC_e": 2376, "ARC_c": 1172,
        "OBQA": 500, "SIQA": 1954, "BoolQ": 3270}

NIAH_COLS = ["S1_1K", "S1_2K", "S1_4K", "S1_8K", "S2_1K", "S2_2K", "S2_4K", "S2_8K", "S3_1K", "S3_2K", "S3_4K",
             "MK_1K", "MK_2K", "MK_4K"]
T3 = {
    "rec": {
        "Mamba-2": [100.0, 100.0, 97.0, 55.8, 99.6, 99.6, 62.6, 21.0, 59.2, 38.6, 14.4, 29.0, 21.2, 21.4],
        "Gated DeltaNet": [99.8, 100.0, 100.0, 97.6, 100.0, 100.0, 87.2, 32.0, 89.8, 54.2, 60.6, 58.0, 37.0, 27.8],
        "KDA": [100.0, 100.0, 99.2, 70.6, 100.0, 100.0, 89.0, 30.6, 77.4, 63.2, 26.2, 54.0, 44.2, 28.0],
        "Mamba-3 SISO": [100.0, 99.0, 63.4, 27.8, 99.8, 99.0, 59.4, 25.2, 60.2, 35.6, 12.2, 44.8, 27.4, 20.2],
        "Mamba-3 MIMO": [100.0, 99.8, 93.0, 35.6, 99.8, 98.8, 64.2, 27.2, 89.2, 72.4, 29.2, 49.4, 19.2, 18.0],
        "Gated DeltaNet-2": [100.0, 100.0, 100.0, 97.8, 100.0, 100.0, 93.0, 39.2, 92.0, 89.8, 31.8, 72.6, 51.4, 37.8],
    },
    "hyb": {
        "Transformer": [100.0, 100.0, 51.2, 0.0, 100.0, 100.0, 44.2, 0.0, 95.8, 94.8, 37.0, 75.6, 66.6, 38.2],
        "Mamba-2": [100.0, 100.0, 51.8, 25.4, 100.0, 99.6, 52.4, 25.8, 97.8, 86.8, 48.0, 82.0, 58.6, 39.0],
        "Gated DeltaNet": [100.0, 100.0, 47.2, 22.4, 100.0, 99.8, 57.3, 25.6, 94.8, 91.2, 47.2, 91.0, 78.4, 44.8],
        "KDA": [100.0, 100.0, 51.8, 26.2, 100.0, 100.0, 56.0, 23.0, 97.2, 93.4, 51.6, 91.4, 84.0, 40.4],
        "Mamba-3 SISO": [100.0, 100.0, 49.6, 26.0, 100.0, 100.0, 58.2, 27.8, 95.0, 90.4, 44.0, 78.8, 65.6, 33.6],
        "Mamba-3 MIMO": [100.0, 100.0, 49.0, 22.8, 100.0, 100.0, 53.0, 27.8, 99.4, 98.4, 54.2, 82.4, 79.0, 46.6],
        "Gated DeltaNet-2": [100.0, 100.0, 55.2, 27.4, 100.0, 100.0, 57.9, 29.2, 99.6, 99.0, 55.6, 93.0, 84.6, 48.0],
    },
}

T4_COLS = ["SWDE", "SQD", "FDA", "TQA", "NQ", "DROP", "Avg"]
T4 = {
    "rec": {
        "Mamba-2": [17.24, 32.38, 14.53, 58.35, 18.91, 19.60, 26.84],
        "Gated DeltaNet": [17.90, 32.67, 18.52, 59.60, 20.16, 19.69, 28.09],
        "Mamba-3 SISO": [17.62, 35.07, 11.08, 58.89, 18.18, 21.32, 27.03],
        "KDA": [22.49, 35.10, 14.90, 58.12, 19.58, 21.80, 28.67],
        "Mamba-3 MIMO": [16.68, 36.65, 17.44, 59.06, 19.16, 21.08, 28.35],
        "Gated DeltaNet-2": [23.65, 36.75, 19.98, 61.37, 19.64, 17.87, 29.88],
    },
    "hyb": {
        "Transformer": [32.21, 38.67, 54.78, 58.09, 22.49, 22.18, 38.07],
        "Mamba-2": [34.67, 40.74, 52.31, 60.13, 25.91, 24.68, 39.74],
        "Gated DeltaNet": [33.18, 42.28, 50.86, 60.60, 25.78, 21.95, 39.11],
        "Mamba-3 SISO": [35.30, 46.42, 54.95, 59.54, 25.91, 23.96, 41.01],
        "KDA": [39.83, 40.10, 53.59, 59.89, 25.27, 22.18, 40.14],
        "Mamba-3 MIMO": [32.33, 44.70, 55.31, 59.00, 26.26, 23.08, 40.11],
        "Gated DeltaNet-2": [41.96, 44.70, 54.68, 62.38, 26.31, 23.67, 42.28],
    },
}

# 표 5 (31.6B 하이브리드 latent-MoE, 300B 토큰)
T5_COLS = ["MMLUPro", "MMLUStr", "HumanEval", "MBPP", "CodeAvg", "GSM8K", "MATH500", "MathAvg", "RACE", "ARCc", "Hella", "Wino", "CsAvg", "Overall"]
T5 = {
    "Mamba-2": [37.41, 61.27, 42.71, 56.32, 49.52, 71.87, 60.80, 66.34, 75.50, 77.56, 77.78, 70.56, 75.35, 60.14],
    "KDA": [37.16, 60.30, 42.83, 58.72, 50.78, 74.68, 64.40, 69.54, 78.47, 78.16, 77.94, 69.14, 75.93, 61.25],
    "Gated DeltaNet-2": [38.00, 61.73, 43.31, 60.06, 51.69, 79.30, 65.20, 72.25, 78.18, 80.12, 78.03, 71.11, 76.86, 62.67],
}
# 문항 수(가정치, 표준 평가 분할): 원문에 없음
N_T5 = {"HumanEval": 164, "MBPP": 500, "GSM8K": 1319, "MATH500": 500, "ARCc": 1172, "Hella": 10042, "Wino": 1267,
        "MMLUPro": 12032, "RACE": 4934}

# 표 6, S.2, S.3 (recurrent-only 1.3B, 단일 실행)
T6 = {
    "w-only (scalar b, channel w)": [16.55, 11.62, 52.45, 90.6, 71.4, 30.6, 28.92],
    "b-only (channel b, scalar w)": [16.12, 11.50, 52.79, 92.1, 84.6, 35.2, 29.51],
    "GDN-2 b in [0,1]": [15.90, 11.41, 53.11, 93.0, 89.8, 37.8, 29.88],
    "GDN-2 b in [0,2]": [15.95, 11.44, 53.04, 93.1, 89.4, 37.6, 29.81],
    "no delta correction": [16.28, 11.60, 52.58, 85.4, 72.1, 30.9, 29.08],
    "shared vector gate b=w": [16.07, 11.49, 52.86, 91.8, 85.2, 35.1, 29.52],
}
T6_COLS = ["Wiki", "LMB_ppl", "Common", "S2_4K", "S3_2K", "MK_4K", "Recall"]

# 표 S.1 (세 시드, 평균 +- 표본 표준편차), 재귀형 1.3B
TS1 = {
    "RWKV-7": {"ppl": (14.27, 0.05), "common": (52.21, 0.14), "recall": (28.54, 0.17)},
    "FG2-GDN+": {"ppl": (14.18, 0.04), "common": (52.38, 0.13), "recall": (28.73, 0.16)},
    "Gated DeltaNet-2": {"ppl": (13.66, 0.03), "common": (53.10, 0.10), "recall": (29.87, 0.12)},
}


def v7():
    r = {}
    # (a) 표 2의 Avg 재계산: LAMBADA acc와 8개 추론 정확도의 단순 평균(9개)
    t2 = {}
    for fam in ("rec", "hyb"):
        for name, row in T2[fam].items():
            avg = float(np.mean(row[2:11]))
            t2[f"{fam}/{name}"] = {"printed": row[11], "recomputed": round(avg, 3), "diff": round(avg - row[11], 3)}
    r["table2_avg_recompute"] = t2
    r["table2_avg_max_abs_diff"] = max(abs(v["diff"]) for v in t2.values())
    # 표 S.1의 첫 시드 = 표 2: Avg ppl = (Wiki + LMB)/2
    g = T2["rec"]["Gated DeltaNet-2"]
    r["tableS1_gdn2_avg_ppl_from_table2"] = round((g[0] + g[1]) / 2, 3)
    r["tableS1_gdn2_avg_ppl_printed_mean"] = 13.66

    # (b) 표 2에서 GDN-2가 1위인 칸 수
    wins = {}
    for fam in ("rec", "hyb"):
        names = list(T2[fam])
        best = {}
        for j, col in enumerate(T2_COLS):
            vals = [T2[fam][n][j] for n in names]
            best[col] = names[int(np.argmin(vals) if col in ("Wiki", "LMB_ppl") else np.argmax(vals))]
        wins[fam] = {"gdn2_best_cols": [c for c, n in best.items() if n == "Gated DeltaNet-2"],
                     "n_cols": len(T2_COLS), "best_by_col": best}
    r["table2_wins"] = wins

    # (c) 표 2: 평균 정확도 차의 표본 오차(문항 수 가정). 각 벤치마크를 독립 이항으로 두고 평균의 SE를 구한다.
    def se_avg(row):
        ses = []
        for col, n in N_T2.items():
            j = T2_COLS.index(col)
            p = row[j] / 100
            ses.append(math.sqrt(p * (1 - p) / n) * 100)
        return math.sqrt(sum(s * s for s in ses)) / len(ses)

    t2z = {}
    for fam in ("rec", "hyb"):
        gd = T2[fam]["Gated DeltaNet-2"]
        for name, row in T2[fam].items():
            if name == "Gated DeltaNet-2":
                continue
            diff = gd[11] - row[11]
            se = math.sqrt(se_avg(gd) ** 2 + se_avg(row) ** 2)  # 짝짓지 않은 표준오차: 보수적(양의 상관을 무시)
            t2z[f"{fam}/{name}"] = {"avg_diff": round(diff, 2), "se_unpaired": round(se, 3), "z": round(diff / se, 2)}
    r["table2_avg_diff_vs_item_sampling_error"] = t2z

    # (d) 표 3: 칸 단위 승패, 격자 크기 점검(0.2 배수 = n = 500 가정)
    mult = {"on_grid": 0, "off_grid": 0, "off_grid_cells": []}
    for fam in ("rec", "hyb"):
        for name, row in T3[fam].items():
            for col, val in zip(NIAH_COLS, row):
                if abs(val * 5 - round(val * 5)) < 1e-6:
                    mult["on_grid"] += 1
                else:
                    mult["off_grid"] += 1
                    mult["off_grid_cells"].append(f"{fam}/{name}/{col}={val}")
    r["table3_grid_0.2_check"] = mult
    t3w = {}
    for fam in ("rec", "hyb"):
        names = list(T3[fam])
        best_cols, lose_cols = [], []
        for j, col in enumerate(NIAH_COLS):
            vals = [T3[fam][n][j] for n in names]
            mx = max(vals)
            if T3[fam]["Gated DeltaNet-2"][j] >= mx - 1e-9:
                best_cols.append(col + ("(공동)" if vals.count(mx) > 1 else ""))
            else:
                lose_cols.append(f"{col}: GDN-2 {T3[fam]['Gated DeltaNet-2'][j]} 대 최고 {mx} ({names[int(np.argmax(vals))]})")
        t3w[fam] = {"gdn2_best": best_cols, "gdn2_not_best": lose_cols}
    r["table3_wins"] = t3w
    # 같은 모델의 재귀형 대 하이브리드(하이브리드가 장문에서 더 나쁜지)
    rv = {}
    for name in ("Gated DeltaNet-2", "KDA", "Gated DeltaNet"):
        rv[name] = {c: (T3["rec"][name][NIAH_COLS.index(c)], T3["hyb"][name][NIAH_COLS.index(c)])
                    for c in ("S1_4K", "S1_8K", "S2_4K", "S2_8K", "S3_1K", "MK_1K")}
    r["table3_recurrent_vs_hybrid_(rec,hyb)"] = rv

    # (e) 표 3의 차이에 이항 오차(n = 500 가정): 같은 칸에서 GDN-2 대 차점 모델
    def binom_z(p1, p2, n=500):
        p1, p2 = p1 / 100, p2 / 100
        se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
        return (p1 - p2) / se if se > 0 else float("inf")

    t3z = {}
    for fam in ("rec", "hyb"):
        for col in ("S2_4K", "S2_8K", "S3_1K", "S3_2K", "S3_4K", "MK_1K", "MK_2K", "MK_4K"):
            j = NIAH_COLS.index(col)
            others = {n: row[j] for n, row in T3[fam].items() if n != "Gated DeltaNet-2"}
            nm = max(others, key=others.get)
            t3z[f"{fam}/{col}"] = {"gdn2": T3[fam]["Gated DeltaNet-2"][j], "runner_up": nm, "value": others[nm],
                                   "diff": round(T3[fam]["Gated DeltaNet-2"][j] - others[nm], 1),
                                   "z_n500": round(binom_z(T3[fam]["Gated DeltaNet-2"][j], others[nm]), 2)}
    r["table3_gdn2_vs_runner_up_z_if_n500"] = t3z

    # (f) 표 4 평균 재계산, GDN-2가 1위인 칸
    t4 = {}
    for fam in ("rec", "hyb"):
        for name, row in T4[fam].items():
            t4[f"{fam}/{name}"] = round(float(np.mean(row[:6])) - row[6], 3)
    r["table4_avg_recompute_diff"] = t4
    r["table4_max_abs_avg_diff"] = max(abs(v) for v in t4.values())
    t4w = {}
    for fam in ("rec", "hyb"):
        names = list(T4[fam])
        t4w[fam] = [c for j, c in enumerate(T4_COLS) if names[int(np.argmax([T4[fam][n][j] for n in names]))] == "Gated DeltaNet-2"]
    r["table4_gdn2_best_cols"] = t4w

    # (g) 표 5 재계산
    t5 = {}
    for name, row in T5.items():
        d = dict(zip(T5_COLS, row))
        code = (d["HumanEval"] + d["MBPP"]) / 2
        math_ = (d["GSM8K"] + d["MATH500"]) / 2
        cs = np.mean([d["RACE"], d["ARCc"], d["Hella"], d["Wino"]])
        mmlu = (d["MMLUPro"] + d["MMLUStr"]) / 2
        overall = np.mean([mmlu, code, math_, cs])
        t5[name] = {"code": [round(code, 3), d["CodeAvg"]], "math": [round(math_, 3), d["MathAvg"]],
                    "commonsense": [round(float(cs), 3), d["CsAvg"]], "overall": [round(float(overall), 3), d["Overall"]]}
    r["table5_recompute_[ours, printed]"] = t5
    best_cnt = 0
    bench = ["MMLUPro", "MMLUStr", "HumanEval", "MBPP", "GSM8K", "MATH500", "RACE", "ARCc", "Hella", "Wino"]
    lost = []
    for c in bench:
        j = T5_COLS.index(c)
        vals = {n: T5[n][j] for n in T5}
        if max(vals, key=vals.get) == "Gated DeltaNet-2":
            best_cnt += 1
        else:
            lost.append(c)
    r["table5_gdn2_best_of_10"] = best_cnt
    r["table5_gdn2_lost_on"] = lost
    # 표 5 차이 대 문항 수 이항 오차(가정치). 짝짓지 않은 SE(보수적).
    t5z = {}
    for nm in ("KDA", "Mamba-2"):
        for c, n in N_T5.items():
            j = T5_COLS.index(c)
            p1, p2 = T5["Gated DeltaNet-2"][j] / 100, T5[nm][j] / 100
            se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
            t5z[f"vs {nm}/{c}(n={n})"] = {"diff": round((p1 - p2) * 100, 2), "z": round((p1 - p2) / se, 2)}
    r["table5_item_sampling_z_unpaired_assumed_n"] = t5z
    # 전체 평균 차의 SE: 4개 범주 평균 각각의 SE를 전파(독립 가정, 문항 수 있는 칸만. MMLU-Str, MBPP 표본 크기 불확실)
    def cat_se(row, cols_n):
        ses = []
        for c, n in cols_n:
            p = row[T5_COLS.index(c)] / 100
            ses.append(math.sqrt(p * (1 - p) / n) * 100)
        return math.sqrt(sum(s * s for s in ses)) / len(ses)

    cats = {"mmlu": [("MMLUPro", 12032)], "code": [("HumanEval", 164), ("MBPP", 500)],
            "math": [("GSM8K", 1319), ("MATH500", 500)], "cs": [("RACE", 4934), ("ARCc", 1172), ("Hella", 10042), ("Wino", 1267)]}
    def overall_se(row):
        return math.sqrt(sum(cat_se(row, v) ** 2 for v in cats.values())) / 4
    t5o = {}
    for nm in ("KDA", "Mamba-2"):
        diff = T5["Gated DeltaNet-2"][-1] - T5[nm][-1]
        se = math.sqrt(overall_se(T5["Gated DeltaNet-2"]) ** 2 + overall_se(T5[nm]) ** 2)
        t5o[nm] = {"overall_diff": round(diff, 2), "se_unpaired": round(se, 3), "z": round(diff / se, 2)}
    r["table5_overall_diff_vs_item_sampling_error(MMLU-Str 제외 근사)"] = t5o

    # (h) 표 6, S.2, S.3: 단일 실행 차이와 시드 표준편차(S.1: 공통 평균 sd 0.10-0.14) 비교, NIAH는 n = 500 가정
    t6 = {}
    base = T6["GDN-2 b in [0,1]"]
    for nm, row in T6.items():
        if nm == "GDN-2 b in [0,1]":
            continue
        d = {c: round(base[j] - row[j], 2) for j, c in enumerate(T6_COLS)}
        zs = {"S2_4K": round(binom_z(base[3], row[3]), 2), "S3_2K": round(binom_z(base[4], row[4]), 2), "MK_4K": round(binom_z(base[5], row[5]), 2)}
        t6[nm] = {"gdn2_minus_variant": d, "niah_z_n500": zs, "common_diff_in_seed_sd_units(0.10)": round((base[2] - row[2]) / 0.10, 2)}
    r["table6_S2_S3_variant_diffs"] = t6

    # (i) 표 S.1: 세 시드 평균 +- sd로 Welch t (n = 3)
    ts1 = {}
    for other in ("RWKV-7", "FG2-GDN+"):
        for key in ("ppl", "common", "recall"):
            (m1, s1), (m2, s2) = TS1["Gated DeltaNet-2"][key], TS1[other][key]
            se = math.sqrt(s1 ** 2 / 3 + s2 ** 2 / 3)
            t = (m1 - m2) / se
            dfree = (s1 ** 2 / 3 + s2 ** 2 / 3) ** 2 / ((s1 ** 2 / 3) ** 2 / 2 + (s2 ** 2 / 3) ** 2 / 2)
            p = 2 * stats.t.sf(abs(t), dfree)
            ts1[f"{other}/{key}"] = {"diff": round(m1 - m2, 3), "t": round(t, 2), "df": round(dfree, 2), "p_two_sided": float(f"{p:.2g}")}
    r["tableS1_welch"] = ts1
    # S.1 대 표 2: RWKV-7과 FG2-GDN+는 표 2에 없다. 같은 표의 KDA(52.28)와 GDN(52.07), 시드 sd 0.10-0.14 가정
    sd = 0.12
    r["table2_gdn2_minus_kda_in_seed_sd_units(sd=0.12 가정)"] = {
        "rec_common": round((53.11 - 52.28) / sd, 2), "hyb_common": round((53.97 - 52.68) / sd, 2),
        "rec_ppl_avg_diff(KDA 14.245 - GDN2 13.655)": round(((16.81 + 11.68) / 2 - (15.90 + 11.41) / 2), 3)}
    # (j) 표 S.5 산술
    s5 = []
    for bs, a, k in ((1, 0.048, 0.046), (2, 0.049, 0.047), (8, 0.056, 0.053), (16, 0.066, 0.062)):
        s5.append({"batch": bs, "latency_ratio": round(a / k, 4), "throughput_ratio": round(k / a, 4)})
    r["tableS5_ratios"] = s5
    # 분해능: 0.001 ms 단위 반올림이 비율에 주는 불확실성(최대 +-0.0005/값)
    r["tableS5_resolution_note"] = "지연 값이 0.001 ms 단위라 비율 불확실성은 약 +-1-2%포인트(0.0005/0.046 = 1.1%). 논문의 '4.3-6.5% 오버헤드'는 이 분해능과 같은 크기"
    # (k) 그림 2 처리량 38.0 -> 36.1 Kt/s
    r["fig2_gdn2_drop_percent"] = round((38.0 - 36.1) / 38.0 * 100, 2)
    return r


def main():
    RES["V1_eq9_eq10_eq13_15_eq17"] = v1()
    RES["V2_recurrent_vs_chunkwise"] = v2()
    RES["V3_tied_reductions"] = v3()
    RES["V4_transition_singular_values"] = v4()
    RES["V5_beta_guard_formula"] = v5()
    RES["V6_params_state"] = v6()
    RES["V7_tables"] = v7()
    OUT.write_text(json.dumps(RES, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
