"""GRPO 클리핑 편향(논문 §4, 부록 B.1)을 작은 이산 예의 전수 열거로 검산한다. 표본 추출과 난수는 쓰지 않는다.

모형: 맥락 없는 K개 토큰 범주형 정책(로짓 z), 롤아웃 묶음 G개, 보상 r_i ~ Bernoulli(gamma)가 토큰과 독립.
목적: 토큰 단위 GRPO 대리 목적 min(R A, clip(R, 1-e, 1+e) A), R = pi_theta(y)/pi_old(y), A = (r - mean)/(std + 1e-9)
(저자 코드 experience_maker.py와 같은 표준화, std는 불편 표준편차).
열거: (y_1..y_G) K^G가지 x (r_1..r_G) 2^G가지 전부에 확률 가중 합. 그래디언트는 로짓에 대한 해석적 식.

검산 1. 클리핑이 없으면 기대 그래디언트가 0이다(논문 B.1.2의 "사소하게 0").
검산 2. 클리핑이 있으면 기대 그래디언트 = mu * sum_y s_y grad pi_theta(y)  (부록 B.1.2 마지막 식).
         s_y = +1 (R < 1-e), -1 (R > 1+e), 0 (그 사이). mu = E[max(A, 0)].
검산 3. G = 16(논문 설정)의 mu와 활성 묶음 비율(전부 같은 보상인 묶음은 A = 0)을 gamma별로 닫힌 식으로 계산한다.
검산 4. 편향의 방향: 현재 정책이 pi_old에서 로짓 공간으로 대칭 섭동됐다고 보고 격자(각 로짓 -a, 0, +a의 3^K점 전수)에서
         평균 낸 편향이 가장 확률 높은 토큰의 확률을 올리는지 본다. 원인 분리를 위해 (A) 표준 클리핑, (B) 로그 대칭 임계,
         (C) 최상위 토큰 확률이 0.5라서 상한 1을 넘지 않는 경우를 비교한다.
결과는 clip_bias_enumeration_results.json. 실행: python -I analysis/clip_bias_enumeration.py (numpy)
"""
import itertools
import json
from math import comb, log
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def advantages(r):
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return (r - r.mean()) / (sd + 1e-9)


def sample_grad(z, z_old, y, A, eps_lo, eps_hi, clip=True):
    """토큰 하나(표본 하나)의 대리 목적의 로짓 그래디언트. 클립 구간이 상수이면 0."""
    p, p_old = softmax(z), softmax(z_old)
    R = p[y] / p_old[y]
    dR = R * (np.eye(len(z))[y] - p)  # dR/dz
    if not clip:
        return A * dR
    s1 = R * A
    s2 = min(max(R, eps_lo), eps_hi) * A
    return A * dR if s1 <= s2 else np.zeros(len(z))


def expected_grad(z, z_old, G, gamma, eps_lo, eps_hi, clip=True):
    K = len(z)
    p_old = softmax(z_old)
    total = np.zeros(K)
    for ys in itertools.product(range(K), repeat=G):
        py = np.prod([p_old[y] for y in ys])
        for rs in itertools.product((0, 1), repeat=G):
            k = sum(rs)
            pr = gamma**k * (1 - gamma) ** (G - k)
            A = advantages(rs)
            g = np.zeros(K)
            for y, a in zip(ys, A):
                if a != 0.0:
                    g += sample_grad(z, z_old, y, a, eps_lo, eps_hi, clip)
            total += py * pr * g / G
    return total


def mu_exact(G, gamma):
    """mu = E[max(A_1, 0)], 한 표본의 표준화 이점(불편 std). 나머지 G-1개의 성공 수 j ~ Bin(G-1, gamma)."""
    mu = 0.0
    for r1 in (0, 1):
        for j in range(G):
            pr = (gamma if r1 else 1 - gamma) * comb(G - 1, j) * gamma**j * (1 - gamma) ** (G - 1 - j)
            rs = [r1] + [1] * j + [0] * (G - 1 - j)
            a = advantages(rs)[0]
            mu += pr * max(a, 0.0)
    return mu


def formula(z, z_old, mu, eps):
    p, p_old = softmax(z), softmax(z_old)
    R = p / p_old
    s = np.where(R < 1 - eps, 1.0, np.where(R > 1 + eps, -1.0, 0.0))
    # grad pi_j(y) wrt z_j' = pi(y)(delta - pi_j')
    g = np.zeros(len(z))
    for y in range(len(z)):
        g += s[y] * p[y] * (np.eye(len(z))[y] - p)
    return mu * g, s


out = {}
eps = 0.2
lo, hi = 1 - eps, 1 + eps

# ---- 검산 1, 2: G=4, K=3, 섭동 위치 여러 곳 ----
G, K, gamma = 4, 3, 0.5
z_old = np.log(np.array([0.7, 0.2, 0.1]))
mu4 = mu_exact(G, gamma)
checks = []
for delta in ([0.0, 0.0, 0.0], [-0.4, 0.3, 0.3], [0.3, -0.5, 0.2], [-0.3, 0.6, -0.1], [0.1, 0.1, -0.6]):
    z = z_old + np.array(delta)
    g_clip = expected_grad(z, z_old, G, gamma, lo, hi, True)
    g_free = expected_grad(z, z_old, G, gamma, lo, hi, False)
    g_form, s = formula(z, z_old, mu4, eps)
    checks.append({
        "delta_logit": delta, "s_y": s.tolist(),
        "E_grad_unclipped": [float(x) for x in g_free], "max_abs_unclipped": float(np.abs(g_free).max()),
        "E_grad_clipped_enum": [float(x) for x in g_clip], "E_grad_clipped_formula": [float(x) for x in g_form],
        "max_abs_enum_minus_formula": float(np.abs(g_clip - g_form).max()),
    })
out["check_G4_K3"] = {"G": G, "K": K, "gamma": gamma, "pi_old": [0.7, 0.2, 0.1], "eps": eps, "mu": mu4, "n_terms_per_point": K**G * 2**G, "points": checks}

# ---- 검산 3: G=16의 mu와 활성 묶음 비율 ----
rows = []
for gam in (0.5, 0.3, 0.7, 0.001):
    G16 = 16
    p_act = 1 - gam**G16 - (1 - gam) ** G16
    mu16 = mu_exact(G16, gam)
    rows.append({"gamma": gam, "G": G16, "P_active_group": p_act, "mu": mu16, "mu_note": "mu = E[max(A,0)]를 비활성 묶음(A=0) 포함 전체에 대해 평균한 값", "active_prompts_per_step_of_64": 64 * p_act})
out["mu_G16"] = rows
# 모집단 std를 썼을 때의 비율(논문 식은 "group-wise standard deviation", 코드는 torch.std 불편)
out["mu_ratio_population_over_unbiased_G16"] = float(np.sqrt(16 / 15))  # std를 모집단 std로 바꾸면 A가 sqrt(G/(G-1))배

# ---- 검산 4: 편향 방향 ----
def drift_on_top(pi_old, a, eps_lo, eps_hi, G=4, gamma=0.5, top=0):
    """섭동 격자(로짓 각각 -a, 0, +a)에서 평균 낸 기대 그래디언트가 최상위 토큰 확률에 주는 1차 변화 d pi_top / d(step)."""
    K = len(pi_old)
    z_old = np.log(np.array(pi_old))
    mu = mu_exact(G, gamma)
    vals = []
    for d in itertools.product((-a, 0.0, a), repeat=K):
        z = z_old + np.array(d)
        p, p_old = softmax(z), softmax(z_old)
        R = p / p_old
        s = np.where(R < eps_lo, 1.0, np.where(R > eps_hi, -1.0, 0.0))
        g = np.zeros(K)
        for y in range(K):
            g += s[y] * p[y] * (np.eye(K)[y] - p)
        g *= mu
        dp = p[top] * (g[top] - float(np.dot(p, g)))
        vals.append(dp)
    return float(np.mean(vals)), float(np.mean(np.array(vals) > 0)), float(np.mean(np.array(vals) < 0))


cases = {
    "A_표준(pi_old 0.85/0.10/0.04/0.01, 임계 0.8/1.2)": ([0.85, 0.10, 0.04, 0.01], lo, hi),
    "B_로그대칭 임계(e^-0.182 / e^+0.182)": ([0.85, 0.10, 0.04, 0.01], float(np.exp(-log(1.2))), 1.2),
    "C_최상위 0.5(상한 1을 못 넘는 효과 없음)": ([0.5, 0.3, 0.15, 0.05], lo, hi),
    "D_균등(특별한 토큰 없음)": ([0.25, 0.25, 0.25, 0.25], lo, hi),
}
drift = {}
for name, (pi, l, h) in cases.items():
    drift[name] = {}
    for a in (0.05, 0.1, 0.2, 0.3, 0.5):
        m, pos, neg = drift_on_top(pi, a, l, h)
        drift[name][str(a)] = {"mean_d_pi_top": m, "frac_grid_points_positive": pos, "frac_negative": neg}
out["drift_on_top_token"] = drift

(HERE / "clip_bias_enumeration_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("mu(G=4,gamma=.5)=", mu4)
for c in checks:
    print(c["delta_logit"], "unclipped max", f"{c['max_abs_unclipped']:.2e}", "enum-formula", f"{c['max_abs_enum_minus_formula']:.2e}", "s", c["s_y"], "E_clip", np.round(c["E_grad_clipped_enum"], 5))
for r in rows:
    print(r)
for n, d in drift.items():
    print(n)
    for a, v in d.items():
        print("  a", a, {k: round(x, 6) for k, x in v.items()})
