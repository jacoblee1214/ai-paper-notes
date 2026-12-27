"""Round and Round We Go! (arXiv:2410.06205) 식 유도 검산과 표 재계산.

작은 무작위 텐서(차원 <= 256, 길이 <= 8192)와 논문 표 수치만 쓴다. 학습, 모델 추론, 합성 시뮬레이션 없음.
시드 고정, CPU, float64. 결과는 rope_checks_results.json.

실행: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I analysis/rope_checks.py
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "rope_checks_results.json"
RES = {}
TWO_PI = 2 * math.pi


def freqs(d, theta):
    """g_k = theta^(-2(k-1)/d), k = 1..d/2 (논문 §2.1)"""
    return theta ** (-2.0 * np.arange(d // 2) / d)


def rho(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def block_rot(g, pos):
    d = 2 * len(g)
    R = np.zeros((d, d))
    for k, gk in enumerate(g):
        R[2 * k:2 * k + 2, 2 * k:2 * k + 2] = rho(pos * gk)
    return R


# ---------------------------------------------------------------- V1: 식 (3), rho(g)^i = rho(i g)
def v1_identity():
    rng = np.random.default_rng(0)
    d, theta = 64, 10000.0
    g = freqs(d, theta)
    R1 = block_rot(g, 1)
    err_pow, err_dot, err_orth = 0.0, 0.0, 0.0
    for i, j in [(0, 0), (3, 7), (10, 2), (50, 49), (40, 3)]:
        q, k = rng.standard_normal(d), rng.standard_normal(d)
        Ri = np.linalg.matrix_power(R1, i)
        Rj = np.linalg.matrix_power(R1, j)
        err_pow = max(err_pow, np.abs(Ri - block_rot(g, i)).max(), np.abs(Rj - block_rot(g, j)).max())
        lhs = (Ri @ q) @ (Rj @ k)
        rhs = q @ block_rot(g, j - i) @ k
        err_dot = max(err_dot, abs(lhs - rhs))
        err_orth = max(err_orth, np.abs(Ri.T @ Ri - np.eye(d)).max())
    RES["V1"] = {"d": d, "max_err_matrix_power_vs_rho_ig": err_pow, "max_err_eq3_dot": err_dot,
                 "max_err_orthogonality": err_orth}


# ---------------------------------------------------------------- V2: Prop 3.1 (임의 거리에서 최대)
def v2_prop31():
    rng = np.random.default_rng(1)
    d, theta, N = 256, 10000.0, 8192
    g = freqs(d, theta)
    psi = rng.standard_normal(d).reshape(-1, 2)  # chunk별 2차원
    w = (psi ** 2).sum(1)                         # |psi^(k)|^2
    E = w.sum()
    m = np.arange(0, N)                           # 거리 i-j = m (m >= 0)
    rows = []
    for r in [0, 1, 5, 100, 1000, 4000]:
        # key = R^r psi, query = psi, 활성(lag m) = sum_k w_k cos((r - m) g_k)  (j-i = -m)
        a = (w[None, :] * np.cos((r - m)[:, None] * g[None, :])).sum(1)
        order = np.argsort(-a)
        top, second = order[0], order[1]
        rows.append({"r": r, "argmax_lag": int(top), "expected": r, "gap_to_second_over_E": float((a[top] - a[second]) / E),
                     "second_lag": int(second)})
    # 직접 행렬 검산 (작은 크기)
    d2 = 16
    g2 = freqs(d2, theta)
    psi2 = rng.standard_normal(d2)
    r = 3
    key = block_rot(g2, r) @ psi2
    acts = [psi2 @ block_rot(g2, -m) @ key for m in range(0, 40)]   # q_i^T R^{j-i} k_j, j-i=-m
    RES["V2"] = {"rows": rows, "dense_check_argmax_lag": int(np.argmax(acts)), "dense_check_expected": r,
                 "note": "r < 0은 미래 키를 가리키므로 인과 마스크에서는 r >= 0만 가능"}


# ---------------------------------------------------------------- V3: Prop 3.2와 감쇠 곡선
def v3_decay():
    out = {}
    theta = 10000.0
    for d in (128, 256):
        g = freqs(d, theta)
        # E[(q^T R^r k)^2] = ||R^r||_F^2 = d (정확, 모든 r)
        frod = {r: float(np.linalg.norm(block_rot(g, r)) ** 2) for r in (0, 1, 100, 5000, 8000)}
        # 전부 1인 q, k: a(r) = sum_k [1,1] rho(r g_k) [1,1]^T = 2 sum_k cos(r g_k)
        r = np.arange(0, 8193)
        a = 2 * np.cos(r[:, None] * g[None, :]).sum(1)
        a_norm = a / a[0]
        out[f"d{d}"] = {
            "fro_sq_R_r": frod,
            "all_ones_a0": float(a[0]),
            "all_ones_norm_at": {str(x): float(a_norm[x]) for x in (1, 10, 100, 500, 1000, 2000, 4000, 8192)},
            "all_ones_rms_norm_r1000_8192": float(np.sqrt((a_norm[1000:] ** 2).mean())),
            "all_ones_max_abs_norm_r1000_8192": float(np.abs(a_norm[1000:]).max()),
            "random_phase_expected_rms": float(math.sqrt(1.0 / (d // 2))),
        }
    # 한 주파수 k가 거리 r에서 cos(r g_k)를 1/2 아래로 내리는 거리 (pi/3)/g_k
    d, g = 256, freqs(256, theta)
    ks = [1, 16, 32, 64, 96, 112, 128]
    out["half_decay_distance"] = {str(k): float((math.pi / 3) / g[k - 1]) for k in ks}
    # 모든 chunk가 q = k = psi (같은 벡터)일 때 활성은 sum w_k cos(r g_k) <= sum w_k: 정렬이면 r=0이 최대
    RES["V3"] = out


# ---------------------------------------------------------------- V4: Prop 5.2 (NoPE 반례)와 5.3 (RoPE 구성)
def v4_positional_heads():
    rng = np.random.default_rng(2)
    # NoPE: [bos, x1, x1]
    worst = 0.0
    for _ in range(2000):
        d = 16
        WQ, WK = rng.standard_normal((d, d)), rng.standard_normal((d, d))
        scale = 10 ** rng.uniform(-1, 1.5)
        bos, x = rng.standard_normal(d), rng.standard_normal(d)
        q3 = scale * WQ @ x
        k = [scale * WK @ bos, scale * WK @ x, scale * WK @ x]
        a = np.array([q3 @ kk for kk in k])
        al = np.exp(a - a.max()); al /= al.sum()
        worst = max(worst, al[2], al[1])
        assert abs(a[1] - a[2]) < 1e-9
    nope = {"trials": 2000, "max_alpha33_or_alpha32_over_trials": float(worst), "bound": 0.5}

    # RoPE: 대각 헤드. 에너지 E를 chunk에 배분하고 최악 위치(i = N-1)에서 alpha_ii >= 0.99가 되는 최소 E
    theta, d, N = 10000.0, 256, 8192
    g = freqs(d, theta)
    m = np.arange(1, N)           # 경쟁 키까지의 거리 (BOS 포함, i = N-1)

    def s_of(weights):
        return (weights[None, :] * 2 * np.sin(m[:, None] * g[None, :] / 2) ** 2).sum(1)

    def alpha(E, s):
        return 1.0 / (1.0 + np.exp(-E * s).sum())

    def need(s, target=0.99):
        lo, hi = 0.0, 1.0
        while alpha(hi, s) < target:
            hi *= 2
            if hi > 1e15:
                return float("inf")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if alpha(mid, s) < target:
                lo = mid
            else:
                hi = mid
        return hi

    def single(k):
        w = np.zeros(len(g)); w[k - 1] = 1.0
        return w

    cases = {}
    for k in (1, 2, 4, 8, 16, 32, 64, 96, 128):
        s = s_of(single(k))
        cases[f"single_k{k}"] = {"g": float(g[k - 1]), "E_needed_alpha99": need(s), "min_s": float(s.min()),
                                  "argmin_lag": int(m[s.argmin()])}
    top8 = np.zeros(len(g)); top8[:8] = 1 / 8
    top32 = np.zeros(len(g)); top32[:32] = 1 / 32
    uni = np.ones(len(g)) / len(g)
    low32 = np.zeros(len(g)); low32[-32:] = 1 / 32
    for name, w in (("top8_equal", top8), ("top32_equal", top32), ("all128_equal", uni), ("lowest32_equal", low32)):
        s = s_of(w)
        cases[name] = {"E_needed_alpha99": need(s), "min_s": float(s.min()), "argmin_lag": int(m[s.argmin()])}
    # 같은 단일 주파수 g=1 (k=1)에서 N을 바꿔 가며 필요한 E (공명 확인)
    res_N = {}
    for Nn in (100, 354, 355, 700, 711, 1000, 8192):
        mm = np.arange(1, Nn)
        s = 2 * np.sin(mm * g[0] / 2) ** 2
        lo, hi = 0.0, 1.0
        f = lambda E: 1.0 / (1.0 + np.exp(-E * s).sum())
        while f(hi) < 0.99 and hi < 1e15:
            hi *= 2
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0.99 else (lo, mid)
        res_N[str(Nn)] = {"E_needed": hi, "min_s": float(s.min()), "argmin_lag": int(mm[s.argmin()])}
    # 2*pi*113 대 710
    res_N["710_minus_2pi_113"] = 710 - 2 * math.pi * 113
    RES["V4"] = {"nope_counterexample": nope, "rope_diagonal_N8192_alpha_target": 0.99, "cases": cases,
                 "single_k1_vs_N": res_N}


# ---------------------------------------------------------------- V5: §5–6, 부록 C, E.1 산술
def v5_semantic_channel():
    out = {}
    th = 10000.0
    g256 = freqs(256, th)
    g128 = freqs(128, th)
    g128_500k = freqs(128, 500000.0)
    out["g_119_gemma7b"] = float(g256[118])
    out["8000_g119_rad"] = float(8000 * g256[118])
    out["8192_g119_rad"] = float(8192 * g256[118])
    out["g_min_d256_theta1e4"] = float(g256[-1])
    out["g_min_d128_theta1e4"] = float(g128[-1])
    out["g_min_d128_theta5e5"] = float(g128_500k[-1])
    # "128k, theta=10,000이면 약 2.04 바퀴"는 1/theta 근사. 실제 g_min로
    out["rev_128k_theta1e4_approx_1_over_theta"] = 128000 / th / TWO_PI
    out["rev_128k_theta1e4_exact_d128"] = 128000 * g128[-1] / TWO_PI
    out["rev_128k_theta1e4_exact_d256"] = 128000 * g256[-1] / TWO_PI
    out["rev_128k_theta5e5_exact_d128"] = 128000 * g128_500k[-1] / TWO_PI
    # Thm 6.1의 N이 충분히 커야 한다: 위상 전체를 덮는 길이 N* ~ 2 pi / g
    out["Nstar_2pi_over_g_min"] = {
        "theta1e4_d256": float(TWO_PI / g256[-1]), "theta1e4_d128": float(TWO_PI / g128[-1]),
        "theta5e5_d128": float(TWO_PI / g128_500k[-1]), "g119_theta1e4_d256": float(TWO_PI / g256[118])}
    # 부록 C: 500000^(-40/64) 대 0.0001, 10000^(-0.8) 대 0.0006
    out["C_500000_pow_-40_64"] = 500000.0 ** (-40 / 64)
    out["C_index_for_1e-4_in_theta5e5_d128"] = float(math.log(1e4) / math.log(5e5) * 64)
    out["C_10000_pow_-0.8"] = 10000.0 ** -0.8
    # 부록 E.1 apostrophe 채널
    qn, kn = np.array([-4.1, 11.3]), np.array([11.2, -3.5])
    qb, kb = np.array([0.7, -1.9]), np.array([-2.5, 1.3])
    out["E1_dot_qnot_knot"] = float(qn @ kn)
    out["E1_dot_qnot_kbos"] = float(qn @ kb)
    nq, nk, nkb = np.linalg.norm(qn), np.linalg.norm(kn), np.linalg.norm(kb)
    ang = lambda v: math.atan2(v[1], v[0])
    gg = g256[118]

    def act(qv, kv, lag):  # q^T rho(-lag*g) k, lag = i - j >= 0
        return float(np.linalg.norm(qv) * np.linalg.norm(kv) * math.cos(ang(kv) - ang(qv) - lag * gg))
    lags = [0, 1000, 4000, 8000, 8192, 16000, 24000, 32000, 48000]
    out["E1_activation_vs_lag"] = {str(L): {"non_bos": act(qn, kn, L), "bos": act(qn, kb, L)} for L in lags}
    # 두 활성의 부호/대소가 바뀌는 첫 거리
    L = np.arange(0, 100001)
    nb = np.array([act(qn, kn, x) for x in L[::10]]); bs = np.array([act(qn, kb, x) for x in L[::10]])
    flip_bos = int(L[::10][np.argmax(bs < 0)]) if (bs < 0).any() else None
    flip_non = int(L[::10][np.argmax(nb > 0)]) if (nb > 0).any() else None
    flip_order = int(L[::10][np.argmax(bs <= nb)]) if (bs <= nb).any() else None
    out["E1_first_lag_bos_activation_negative"] = flip_bos
    out["E1_first_lag_nonbos_activation_positive"] = flip_non
    out["E1_first_lag_bos_not_above_nonbos"] = flip_order
    RES["V5"] = out


# ---------------------------------------------------------------- V6: p-RoPE 코드 이식 (부록 D) 검산
def apply_p_rope(x, pos, head_dim, max_wavelength=10000.0, p=1.0):
    """부록 D의 jax 코드를 numpy로 옮긴 것 (x: [L, head_dim], pos: [L])"""
    rope_angles = int(p * head_dim // 2)
    nope_angles = head_dim // 2 - rope_angles
    fraction = 2.0 * np.arange(0, rope_angles) / head_dim
    timescale = max_wavelength ** fraction
    timescale = np.pad(timescale, (0, nope_angles), mode="constant", constant_values=(0, np.inf))
    sin_in = pos[:, None] / timescale[None, :]
    sin, cos = np.sin(sin_in), np.cos(sin_in)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def v6_prope():
    rng = np.random.default_rng(3)
    d, L, theta = 64, 40, 10000.0
    q, k = rng.standard_normal((L, d)), rng.standard_normal((L, d))
    pos = np.arange(L, dtype=float)
    out = {}
    # p=1은 표준 RoPE(분할 배치) = 블록 대각 rho(g_k)와 차원 순열만 다름
    g = freqs(d, theta)
    perm = np.concatenate([[k_, k_ + d // 2] for k_ in range(d // 2)])
    qp = apply_p_rope(q, pos, d, theta, 1.0)
    dense = np.stack([block_rot(g, int(i)) @ q[i][perm] for i in range(L)])
    out["p1_vs_blockdiag_maxerr"] = float(np.abs(qp[:, perm] - dense).max())
    out["p0_is_identity_maxerr"] = float(np.abs(apply_p_rope(q, pos, d, theta, 0.0) - q).max())
    # 상대 위치 성질: 점수가 lag의 함수
    def score(p, i, j):
        return float(apply_p_rope(q, pos, d, theta, p)[i] @ apply_p_rope(k, pos, d, theta, p)[j])
    # 같은 (q,k) 내용을 여러 위치로 옮겨 보기
    def score_shift(p, i, j, shift):
        pos2 = pos + shift
        return float(apply_p_rope(q, pos2, d, theta, p)[i] @ apply_p_rope(k, pos2, d, theta, p)[j])
    out["shift_invariance_maxerr"] = max(abs(score_shift(p, 5, 2, s) - score_shift(p, 5, 2, 0))
                                          for p in (0.25, 0.75, 1.0) for s in (0, 7, 100, 3333))
    # p-RoPE에서 회전 안 하는 chunk의 기여는 거리와 무관 (정확히 상수)
    p = 0.75
    nrot = int(p * d // 2)
    a_q, b_q = np.split(q, 2, axis=-1)
    a_k, b_k = np.split(k, 2, axis=-1)
    unrot = lambda i, j: float(a_q[i, nrot:] @ a_k[j, nrot:] + b_q[i, nrot:] @ b_k[j, nrot:])
    qr, kr = apply_p_rope(q, pos, d, theta, p), apply_p_rope(k, pos, d, theta, p)
    aq2, bq2 = np.split(qr, 2, axis=-1)
    ak2, bk2 = np.split(kr, 2, axis=-1)
    un2 = lambda i, j: float(aq2[i, nrot:] @ ak2[j, nrot:] + bq2[i, nrot:] @ bk2[j, nrot:])
    out["unrotated_chunks_unchanged_maxerr"] = max(abs(un2(i, j) - unrot(i, j)) for i in range(L) for j in range(L))
    # Gemma 2B 설정 (head_dim 256, theta 1e4): 어떤 주파수를 남기나
    hd = 256
    gg = freqs(hd, theta)
    kept = {}
    for p in (0.25, 0.5, 0.75, 1.0):
        n = int(p * hd // 2)
        kept[str(p)] = {"kept_chunks": n, "dropped_chunks": hd // 2 - n,
                        "g_min_kept": float(gg[n - 1]) if n else None,
                        "wavelength_min_kept_tokens": float(TWO_PI / gg[n - 1]) if n else None,
                        "g_max_dropped": float(gg[n]) if n < hd // 2 else None,
                        "turns_at_8192_for_lowest_kept": float(8192 * gg[n - 1] / TWO_PI) if n else None,
                        "turns_at_8192_for_highest_dropped": float(8192 * gg[n] / TWO_PI) if n < hd // 2 else None}
    out["gemma2b_head256_kept"] = kept
    # 파장이 문맥보다 긴 chunk 수
    out["chunks_wavelength_gt_8192_d256"] = int((TWO_PI / gg > 8192).sum())
    out["chunks_wavelength_gt_8192_idx_first"] = int(np.argmax(TWO_PI / gg > 8192) + 1)
    out["chunks_less_than_one_turn_at_131072_d256_theta1e4"] = int((131072 * gg / TWO_PI < 1).sum())
    # "partial rotary"(NeoX식, 회전 차원 수에 맞춰 주파수 재배치) 대안일 때 최저 주파수
    rot = int(0.75 * hd)
    gp = theta ** (-2.0 * np.arange(rot // 2) / rot)
    out["neox_style_partial_0.75_g_min"] = float(gp[-1])
    out["neox_style_partial_0.75_turns_at_8192"] = float(8192 * gp[-1] / TWO_PI)
    RES["V6"] = out


# ---------------------------------------------------------------- V7: 표 2 재계산, 표 3-5
def v7_tables():
    t2 = {  # 논문 표 2 (v3)
        "NoPE": (4.8594, 6.6429), "RoPE_theta10k": (4.4627, 6.4429), "RoPE_theta500k": (4.4485, 6.4593),
        "0.75-RoPE_reversed": (4.4592, 6.4683), "0.75-RoPE_partial": (4.4537, 6.4562),
        "0.25-RoPE": (4.5302, 6.5111), "0.75-RoPE": (4.4414, 6.4422)}
    base = t2["RoPE_theta10k"]
    rows = {}
    for name, (w, f) in t2.items():
        rows[name] = {"wiki": w, "flan": f,
                      "wiki_pct_vs_rope10k": 100 * (w / base[0] - 1), "flan_pct_vs_rope10k": 100 * (f / base[1] - 1),
                      "wiki_nats_vs_rope10k": math.log(w / base[0]), "flan_nats_vs_rope10k": math.log(f / base[1])}
    rank = {"wiki": sorted(t2, key=lambda n: t2[n][0]), "flan": sorted(t2, key=lambda n: t2[n][1])}
    # 두 단일 실행의 차이가 5% 유의가 되려면 시드별 손실 표준편차가 얼마 아래여야 하나: diff > 1.96*sqrt(2)*sigma
    need = {}
    for lab, (n1, n2) in {"0.75-RoPE vs RoPE10k": ("0.75-RoPE", "RoPE_theta10k"),
                          "0.75-RoPE vs RoPE500k": ("0.75-RoPE", "RoPE_theta500k"),
                          "0.75-RoPE vs 0.75partial": ("0.75-RoPE", "0.75-RoPE_partial"),
                          "0.75-RoPE vs 0.75reversed": ("0.75-RoPE", "0.75-RoPE_reversed")}.items():
        for di, ds in enumerate(("wiki", "flan")):
            diff = abs(math.log(t2[n1][di] / t2[n2][di]))
            need[f"{lab} / {ds}"] = {"diff_nats": diff, "sigma_seed_must_be_below": diff / (1.96 * math.sqrt(2))}
    # 대용 척도: 기본 RoPE 계열 5개 변형(RoPE10k, 500k, 0.75 partial/reversed, 0.75)의 손실(nats) 표본 표준편차.
    # 변형 사이의 실제 효과도 섞여 있어 시드 표준편차의 상한에 가깝다(가정).
    proxy = {}
    for di, ds in enumerate(("wiki", "flan")):
        vals = np.array([math.log(t2[n][di] / base[di]) for n in ("RoPE_theta10k", "RoPE_theta500k", "0.75-RoPE_reversed", "0.75-RoPE_partial", "0.75-RoPE")])
        sd = float(vals.std(ddof=1))
        d075 = math.log(t2["0.75-RoPE"][di] / base[di])
        proxy[ds] = {"sd_nats": sd, "range_nats": float(vals.max() - vals.min()),
                     "diff_075_vs_rope10k_nats": d075, "z_pair_if_sigma_is_proxy": abs(d075) / (math.sqrt(2) * sd)}
    # 학습 토큰 수와 Wiki 반복 횟수 추정
    tokens = 10000 * 512 * 8192
    wiki_bytes_train = 0.9 * 19.88 * 2 ** 30
    epochs = {f"{bpt}_bytes_per_token": tokens / (wiki_bytes_train / bpt) for bpt in (3.5, 4.0, 4.5)}
    # Table 3-5: 대각 / 상한
    t3 = {"UB": [182.34, 203.65, 483.97, 141.48, 130.71, 168.52, 122.31], "diag": [119.60, 156.93, 383.00, 98.47, 92.15, 137.10, 90.71],
          "prev": [-8.45, 76.67, 82.13, 29.01, 45.33, 73.04, 55.25]}
    t4 = {"UB": [64.42, 112.43, 51.97, 52.69, 67.10, 116.41, 67.37], "diag": [55.84, 96.52, 45.75, 44.00, 53.83, 105.47, 57.78],
          "prev": [-9.63, 32.51, 29.49, 25.96, 20.08, 19.95, 6.07]}
    t5 = {"UB": [76.54, 79.13, 102.41, 61.34, 54.54, 56.62, 57.2], "diag": [3.29, 5.21, -1.46, 4.23, 4.61, 2.47, 3.08],
          "prev": [31.04, 35.31, 18.91, 19.72, 18.96, 17.46, 13.67]}
    ratios = {}
    for nm, t in (("T3_L1H5_diag_head", t3), ("T4_L27H8_diag_head", t4), ("T5_L1H8_prev_head", t5)):
        ub = np.array(t["UB"])
        r_d, r_p = np.array(t["diag"]) / ub, np.array(t["prev"]) / ub
        ratios[nm] = {"diag_over_UB": [round(float(x), 3) for x in r_d], "prev_over_UB": [round(float(x), 3) for x in r_p],
                      "diag_mean": float(r_d.mean()), "prev_mean": float(r_p.mean()),
                      "implied_angle_deg_diag_mean": float(np.degrees(np.arccos(np.clip(r_d.mean(), -1, 1)))),
                      "implied_angle_deg_prev_mean": float(np.degrees(np.arccos(np.clip(r_p.mean(), -1, 1))))}
    RES["V7"] = {"table2": rows, "rank_best_first": rank, "proxy_sigma": proxy, "sigma_threshold": need,
                 "train_tokens": tokens, "wiki_epochs_estimate": epochs,
                 "tables_3_5_ratio": ratios}


def main():
    v1_identity(); v2_prop31(); v3_decay(); v4_positional_heads(); v5_semantic_channel(); v6_prope(); v7_tables()
    OUT.write_text(json.dumps(RES, indent=1, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
