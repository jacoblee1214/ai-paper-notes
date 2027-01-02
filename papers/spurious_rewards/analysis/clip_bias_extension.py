"""clip_bias_enumeration.py의 확장(R2): 작은 이산 예의 전수 열거로 식 2의 클리핑 편향을 세 방향으로 넓힌다. 난수·표본 추출 없음.

  X1  토큰 위치가 둘 이상인 시퀀스(위치마다 다른 맥락 없는 범주형 정책, 시퀀스 손실 = 길이로 나눈 토큰 합 `1/|y|`).
      (y_i의 모든 위치) K^(G L) x (r_1..r_G) 2^G가지를 전부 열거해, 위치 t의 기대 그래디언트가 (1/L) x 단일 토큰 닫힌 식
      `mu * sum_y s_y grad pi_t(y)` 과 같은지 본다(이점이 토큰과 독립이면 위치가 서로 섞이지 않아야 한다).
  X2  클립 상한 0.28(DAPO의 Clip-Higher, 하한은 0.2): 대칭 섭동 격자에서 평균 낸 편향이 최상위 토큰 확률에 주는 변화를 표준 클리핑(0.2/0.2),
      Clip-Higher(0.2/0.28), 양쪽 0.28, 클리핑 없음과 비교한다. 논문 §4 기제가 옳다면 위쪽 억제 영역(R > 1 + eps_high)이 줄어 편향의 크기가 달라져야 한다
      (05 P2의 예측: 무작위 보상의 편향이 작아진다).
  X3  토큰에 따라 시퀀스 길이가 다른 경우의 `1/|y|`: 결정 토큰 y의 시퀀스 길이 l_y가 다르면 결정 토큰의 가중이 1/l_y가 된다
      (결정 토큰 뒤의 토큰들은 정책이 고정이라 그래디언트에 기여하지 않는다고 둠). 기대 그래디언트가 `mu * sum_y s_y / l_y * grad pi(y)` 인지 열거로 확인하고,
      최상위 토큰이 가장 긴 경우/가장 짧은 경우의 편향 방향과 크기를 비교한다.

결과는 clip_bias_extension_results.json. 실행: python -I analysis/clip_bias_extension.py (numpy)
"""
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def advantages(r):
    r = np.asarray(r, float)
    return (r - r.mean()) / (r.std(ddof=1) + 1e-9)


def mu_exact(G, gamma):
    mu = 0.0
    for r1 in (0, 1):
        for j in range(G):
            pr = (gamma if r1 else 1 - gamma) * comb(G - 1, j) * gamma**j * (1 - gamma) ** (G - 1 - j)
            rs = [r1] + [1] * j + [0] * (G - 1 - j)
            mu += pr * max(advantages(rs)[0], 0.0)
    return mu


def formula_pos(z, z_old, mu, lo, hi, w=None):
    """위치(또는 결정 토큰)의 기대 그래디언트 `mu sum_y w_y s_y grad pi(y)` (w 기본 1)."""
    p, p_old = softmax(z), softmax(z_old)
    R = p / p_old
    s = np.where(R < lo, 1.0, np.where(R > hi, -1.0, 0.0))
    K = len(z)
    w = np.ones(K) if w is None else np.asarray(w, float)
    g = np.zeros(K)
    for y in range(K):
        g += w[y] * s[y] * p[y] * (np.eye(K)[y] - p)
    return mu * g, s


out = {}
lo, hi = 0.8, 1.2

# ---- X1: 위치 둘 이상
x1 = []
for (K, L, G, gamma) in ((3, 2, 4, 0.5), (3, 3, 3, 0.5)):
    pi_old = [np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.3, 0.2]), np.array([0.6, 0.3, 0.1])][:L]  # 위치마다 다른 사전 분포
    z_old = [np.log(p) for p in pi_old]
    deltas = [[np.array([-0.4, 0.3, 0.3]), np.array([0.2, -0.3, 0.1]), np.array([0.3, -0.2, -0.1])][:L], [np.array([0.3, -0.5, 0.2]), np.array([-0.3, 0.4, 0.1]), np.array([0.1, 0.2, -0.3])][:L]]
    combos = np.array(list(itertools.product(range(K), repeat=G * L))).reshape(-1, G, L)  # (n_combos, G, L)
    rs_all = list(itertools.product((0, 1), repeat=G))
    for dl in deltas:
        z = [zo + d for zo, d in zip(z_old, dl)]
        p = [softmax(a) for a in z]
        po = [softmax(a) for a in z_old]
        R = [p[t] / po[t] for t in range(L)]
        py = np.ones(len(combos))
        for t in range(L):
            py *= np.prod(po[t][combos[:, :, t]], axis=1)
        total = [np.zeros(K) for _ in range(L)]
        for rs in rs_all:
            k = sum(rs)
            pr = gamma**k * (1 - gamma) ** (G - k)
            A = advantages(rs)
            for t in range(L):
                # 토큰 y에서 기여: (A/L) * dR/dz_t * 1[활성]; 활성 = R A <= clip(R) A
                tab = np.zeros((G, K, K))
                for i in range(G):
                    for y in range(K):
                        a = A[i]
                        if a == 0.0:
                            continue
                        s1 = R[t][y] * a
                        s2 = min(max(R[t][y], lo), hi) * a
                        if s1 <= s2:
                            tab[i, y] = a / L * R[t][y] * (np.eye(K)[y] - p[t])
                contrib = np.zeros(K)
                for i in range(G):
                    contrib += (py[:, None] * tab[i][combos[:, i, t]]).sum(axis=0)
                total[t] += pr * contrib / G
        mu = mu_exact(G, gamma)
        diffs = []
        for t in range(L):
            f, _ = formula_pos(z[t], z_old[t], mu, lo, hi)
            diffs.append(float(np.abs(total[t] - f / L).max()))
        x1.append({"K": K, "L": L, "G": G, "n_terms": int(len(combos) * 2**G), "max_abs_enum_minus_formula_over_L": max(diffs), "per_position": diffs,
                   "E_grad_pos0_enum": [float(v) for v in total[0]], "E_grad_pos0_single_token_formula_over_L": [float(v) for v in formula_pos(z[0], z_old[0], mu, lo, hi)[0] / L]})
out["X1_multi_position"] = x1


# ---- X2: Clip-Higher
def drift_grid(pi_old, a, lo_, hi_, G=4, gamma=0.5, w=None, top=0):
    K = len(pi_old)
    z_old = np.log(np.array(pi_old))
    mu = mu_exact(G, gamma)
    vals, active = [], []
    for d in itertools.product((-a, 0.0, a), repeat=K):
        z = z_old + np.array(d)
        g, s = formula_pos(z, z_old, mu, lo_, hi_, w)
        p = softmax(z)
        vals.append(p[top] * (g[top] - float(np.dot(p, g))))
        active.append(float(np.mean(s != 0)))
    return float(np.mean(vals)), float(np.mean(np.abs(vals))), float(np.mean(np.array(vals) > 0)), float(np.mean(np.array(vals) < 0)), float(np.mean(active))


PI = [0.85, 0.10, 0.04, 0.01]
cfgs = {"표준 0.2/0.2": (0.8, 1.2), "Clip-Higher 0.2/0.28": (0.8, 1.28), "양쪽 0.28": (0.72, 1.28), "클리핑 없음": (0.0, 1e9)}
x2 = {}
for name, (l_, h_) in cfgs.items():
    x2[name] = {}
    for a in (0.05, 0.1, 0.2, 0.3, 0.5):
        m, ma, pos, neg, act = drift_grid(PI, a, l_, h_)
        x2[name][str(a)] = {"mean_d_pi_top": m, "mean_abs_d_pi_top": ma, "frac_pos": pos, "frac_neg": neg, "frac_tokens_clipped_active": act}
out["X2_clip_higher"] = {"pi_old": PI, "G": 4, "gamma": 0.5, "cases": x2}
# 사전 분포가 다른 정책 둘(더 평평한 것, 더 뾰족한 것)에서도
x2b = {}
for label, pi in (("평평 0.5/0.3/0.15/0.05", [0.5, 0.3, 0.15, 0.05]), ("뾰족 0.95/0.03/0.015/0.005", [0.95, 0.03, 0.015, 0.005])):
    x2b[label] = {}
    for name in ("표준 0.2/0.2", "Clip-Higher 0.2/0.28"):
        l_, h_ = cfgs[name]
        x2b[label][name] = {str(a): drift_grid(pi, a, l_, h_)[0] for a in (0.1, 0.2, 0.3, 0.5)}
out["X2_other_priors"] = x2b

# ---- X3: 결정 토큰별 길이 1/l_y
K, G, gamma = 3, 4, 0.5
pi_old = np.array([0.7, 0.2, 0.1])
z_old = np.log(pi_old)
x3 = []
for lens in ((1, 1, 1), (4, 2, 1), (1, 2, 4), (2, 2, 2)):
    lens = np.array(lens, float)
    w = 1.0 / lens
    for delta in ([-0.4, 0.3, 0.3], [0.3, -0.5, 0.2]):
        z = z_old + np.array(delta)
        p, po = softmax(z), softmax(z_old)
        R = p / po
        total = np.zeros(K)
        for ys in itertools.product(range(K), repeat=G):
            pyy = np.prod([po[y] for y in ys])
            for rs in itertools.product((0, 1), repeat=G):
                k = sum(rs)
                pr = gamma**k * (1 - gamma) ** (G - k)
                A = advantages(rs)
                g = np.zeros(K)
                for y, a in zip(ys, A):
                    if a == 0.0:
                        continue
                    s1, s2 = R[y] * a, min(max(R[y], lo), hi) * a
                    if s1 <= s2:
                        g += a * w[y] * R[y] * (np.eye(K)[y] - p)  # 결정 토큰만 정책에 의존, 길이 l_y로 나눔
                total += pyy * pr * g / G
        f, s = formula_pos(z, z_old, mu_exact(G, gamma), lo, hi, w)
        x3.append({"lengths": lens.tolist(), "delta_logit": delta, "s_y": s.tolist(), "max_abs_enum_minus_formula": float(np.abs(total - f).max()), "E_grad_enum": [float(v) for v in total]})
out["X3_length_norm_enum"] = x3
drift3 = {}
for lens in ((1, 1, 1, 1), (8, 4, 2, 1), (1, 2, 4, 8)):
    w = 1.0 / np.array(lens, float)
    drift3[str(lens)] = {str(a): drift_grid(PI, a, lo, hi, w=w)[0:4] for a in (0.1, 0.2, 0.3, 0.5)}
out["X3_drift_by_length_assignment"] = {"pi_old": PI, "note": "값 = (평균 d pi_top, 평균 절댓값, 양의 비율, 음의 비율). 길이는 토큰 0(최상위)부터", "cases": drift3}

(HERE / "clip_bias_extension_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for r in x1:
    print("X1", r["K"], r["L"], r["G"], r["n_terms"], "max|enum - formula/L|", f"{r['max_abs_enum_minus_formula_over_L']:.2e}")
for name, d in x2.items():
    print("X2", name, {a: (round(v["mean_d_pi_top"] * 1e3, 3), round(v["frac_pos"], 3), round(v["frac_tokens_clipped_active"], 3)) for a, v in d.items()})
print("X2b", json.dumps({k: {n: {a: round(v * 1e3, 3) for a, v in d.items()} for n, d in v_.items()} for k, v_ in x2b.items()}, ensure_ascii=False))
print("X3 enum max diff", max(r["max_abs_enum_minus_formula"] for r in x3))
for k, d in drift3.items():
    print("X3", k, {a: (round(v[0] * 1e3, 3), round(v[2], 3)) for a, v in d.items()})
