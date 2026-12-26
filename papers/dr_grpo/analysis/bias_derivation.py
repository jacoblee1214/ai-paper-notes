"""Dr. GRPO 편향 식(길이 1/|o|, 질문별 std 나눔)의 유도 검산. 모델 추론·학습 없이 정확한 열거만 한다.

설정(논문 §3.1, 부록 A): 한 질문에 대해 정책이 K개 "응답"(전체 시퀀스) 위의 softmax(logits θ)이고, 응답 k는 보상 R_k, 길이 L_k를 갖는다.
토큰별 정책 기울기의 합은 시퀀스 로그확률의 기울기이므로, 응답 k를 뽑았을 때 토큰 합 기울기는 s_k = e_k - p (p = softmax(θ)).
그룹 G개를 독립 표집하면 표본 조합 K^G개를 전부 열거해 기대를 정확히(Fraction) 또는 float64로 계산한다(표본 평균 근사 없음).

추정량(on-policy, 비율=1, 클리핑 없음 가정):
  dr          : (1/G) sum_i A_i s_i / Lmax                      (A_i = R_i - mean R, Dr. GRPO. Lmax는 상수라 Lmax=1로 두고 비교)
  grpo        : (1/G) sum_i (A_i / std) s_i / L_i               (GRPO. std는 ddof=1(공식 코드의 torch.std) 또는 ddof=0)
  no_std      : (1/G) sum_i A_i s_i / L_i                       (길이 정규화만 남김)
  no_len      : (1/G) sum_i (A_i / std) s_i                     (std 정규화만 남김)
  tokmean     : sum_i A_i s_i / sum_j L_j                       (그룹 단위 토큰 평균, 논문 목록 2의 variant2 꼴)
참 기울기: grad J = diag(p) (R - p.R)  (성분 k: p_k (R_k - J)).

실행: python3 -I bias_derivation.py  -> bias_results.json  (CPU 한 스레드 수 초)
"""
import itertools
import json
from fractions import Fraction as F
from math import comb, sqrt
from pathlib import Path

import numpy as np
import sympy as sp

OUT = Path(__file__).with_name("bias_results.json")


def softmax_grad_vectors(p):
    K = len(p)
    return [[(1 if j == k else 0) - p[j] for j in range(K)] for k in range(K)]


def true_grad(p, R):
    J = sum(pk * rk for pk, rk in zip(p, R))
    return [pk * (rk - J) for pk, rk in zip(p, R)]


def expected_estimator(p, R, L, G, kind, ddof=1, exact=False):
    """K^G 표본 조합을 전부 열거한 기대 기울기(길이 K 벡터)."""
    K = len(p)
    S = softmax_grad_vectors(p)
    tot = [F(0) if exact else 0.0 for _ in range(K)]
    for combo in itertools.product(range(K), repeat=G):
        w = F(1) if exact else 1.0
        for k in combo:
            w = w * p[k]
        rs = [R[k] for k in combo]
        ls = [L[k] for k in combo]
        mean = sum(rs) / G if not exact else sum(F(r) for r in rs) / G
        adv = [r - mean for r in rs]
        if kind in ("grpo", "no_len"):
            var = sum(a * a for a in adv) / (G - ddof)
            sd = sqrt(float(var))
            if sd < 1e-12:
                continue  # 모두 같은 보상이면 A=0 (공식 코드는 std+1e-8로 나눠 0)
            coef = [float(a) / sd for a in adv]
        else:
            coef = adv
        g = [F(0) if exact else 0.0 for _ in range(K)]
        sumL = sum(ls)
        for c, k, l in zip(coef, combo, ls):
            if kind in ("grpo", "no_std"):
                scale = c / l
            elif kind in ("dr", "no_len"):
                scale = c
            elif kind == "tokmean":
                scale = c / sumL
            else:
                raise ValueError(kind)
            for j in range(K):
                g[j] += scale * S[k][j]
        div = G if kind != "tokmean" else 1
        for j in range(K):
            tot[j] += w * g[j] / div
    return tot


def cos(a, b):
    a = np.array([float(x) for x in a])
    b = np.array([float(x) for x in b])
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def d_len_wrong(p, R, L, g):
    """logit을 방향 g로 미소 이동할 때 오답 응답의 평균 길이 E[L | 오답]과 전체 E[L], 정답률 J의 1차 변화율."""
    pg = sum(pk * gk for pk, gk in zip(p, g))
    dp = [pk * (gk - pg) for pk, gk in zip(p, g)]
    wrong = [k for k in range(len(p)) if R[k] == 0]
    pw = sum(p[k] for k in wrong)
    dpw = sum(dp[k] for k in wrong)
    Lw = sum(p[k] * L[k] for k in wrong) / pw
    dLw = (sum(dp[k] * L[k] for k in wrong) - Lw * dpw) / pw
    dL = sum(dp[k] * L[k] for k in range(len(p)))
    dJ = sum(dp[k] * R[k] for k in range(len(p)))
    return {"dJ": float(dJ), "dE_len": float(dL), "dE_len_wrong": float(dLw), "dLwrong_per_dJ": float(dLw / dJ)}


def main():
    res = {}

    # 1) 부록 A의 leave-one-out 동치: (G/(G-1)) (R_i - mean) = R_i - mean_{j != i} R_j  (기호 검산)
    G, Ri, S = sp.symbols("G R_i S", positive=True)  # S = sum_{j != i} R_j
    mean = (Ri + S) / G
    loo = Ri - S / (G - 1)
    res["loo_identity_residual"] = str(sp.simplify(G / (G - 1) * (Ri - mean) - loo))

    # 2) 응답 4개 예: (정답 짧음, 정답 김, 오답 짧음, 오답 김)
    p = [F(1, 5), F(1, 10), F(3, 10), F(2, 5)]
    R = [1, 1, 0, 0]
    L = [F(200), F(800), F(200), F(1000)]
    names = ["정답 짧음(200)", "정답 김(800)", "오답 짧음(200)", "오답 김(1000)"]
    gJ = true_grad(p, R)
    res["setup"] = {"p": [str(x) for x in p], "R": R, "L": [str(x) for x in L], "names": names, "grad_J": [float(x) for x in gJ]}

    out = {}
    for Gn in (2, 4):
        # Dr. GRPO 기대 = (G-1)/G grad J 를 정확히(분수) 확인
        e_dr = expected_estimator(p, R, L, Gn, "dr", exact=True)
        target = [F(Gn - 1, Gn) * x for x in gJ]
        out[f"G{Gn}_dr_equals_(G-1)/G_gradJ_exact"] = all(a == b for a, b in zip(e_dr, target))
    res["dr_unbiased_check"] = out

    G = 4
    kinds = [("dr", 1), ("no_len", 1), ("no_std", 1), ("grpo", 1), ("grpo", 0), ("tokmean", 1)]
    table = []
    for kind, ddof in kinds:
        e = expected_estimator(p, R, L, G, kind, ddof=ddof, exact=False)
        ratio = [float(e[k]) / float(gJ[k]) for k in range(4)]
        table.append({
            "estimator": kind, "ddof": ddof,
            "expected_grad": [float(x) for x in e],
            "cos_with_gradJ": cos(e, gJ),
            "ratio_to_gradJ": ratio,
            **d_len_wrong(p, R, L, e),
        })
    res["example_G4"] = table

    # 3) 같은 비교를 G=8에서 (열거 65536개, float)
    G = 8
    table8 = []
    for kind, ddof in [("dr", 1), ("grpo", 1), ("tokmean", 1)]:
        e = expected_estimator(p, R, L, G, kind, ddof=ddof)
        table8.append({"estimator": kind, "ddof": ddof, "cos_with_gradJ": cos(e, gJ), **d_len_wrong(p, R, L, e)})
    res["example_G8"] = table8

    # 4) 질문 난이도 편향: 성공확률 p인 이진 질문(응답 길이 동일)에서 GRPO/Dr. GRPO 기대 기울기 비
    #    z = 성공 로짓: s_i = R_i - p. Dr: (G-1)/G p(1-p). GRPO: (1/G) E[sum_i (A_i/std)(R_i - p)]
    def grpo_binary(pp, G, ddof):
        tot = 0.0
        for k in range(1, G):  # k개 성공
            prob = comb(G, k) * pp**k * (1 - pp) ** (G - k)
            m = k / G
            var = (k * (1 - m) ** 2 + (G - k) * m**2) / (G - ddof)
            sd = sqrt(var)
            g = sum(((1 if i < k else 0) - m) / sd * ((1 if i < k else 0) - pp) for i in range(G)) / G
            tot += prob * g
        return tot

    diff = {}
    for Gn in (2, 8, 16):
        rows = []
        for pp in (0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98):
            dr = (Gn - 1) / Gn * pp * (1 - pp)
            rows.append({"p": pp, "dr": dr, "grpo_ddof1": grpo_binary(pp, Gn, 1), "ratio_ddof1": grpo_binary(pp, Gn, 1) / dr,
                         "ratio_ddof0": grpo_binary(pp, Gn, 0) / dr})
        diff[f"G{Gn}"] = rows
    res["difficulty_weight_ratio"] = diff

    # 5) 응답 길이만 다른 정답 두 개: 토큰당 가중과 시퀀스당 가중
    res["per_token_weight"] = {
        "GRPO(A>0, 길이 200 대 800)": {"200": 1 / 200, "800": 1 / 800, "ratio": 4.0},
        "Dr.GRPO": "모든 토큰 1/Lmax (Lmax=3000)",
    }
    res["max_std_weight_ratio"] = {str(Gn): Gn / (2 * sqrt(Gn - 1)) for Gn in (2, 4, 8, 16, 64)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
    print(json.dumps({k: res[k] for k in ("loo_identity_residual", "dr_unbiased_check")}, ensure_ascii=False))
    for t in table:
        print(t["estimator"], t["ddof"], "cos=%.4f" % t["cos_with_gradJ"], "dJ=%.5f dE_len=%.3f dLwrong=%.3f dLwrong/dJ=%.0f" % (t["dJ"], t["dE_len"], t["dE_len_wrong"], t["dLwrong_per_dJ"]), [round(x, 3) for x in t["ratio_to_gradJ"]])
    for t in table8:
        print("G8", t)
    for k, rows in diff.items():
        print(k, [(r["p"], round(r["ratio_ddof1"], 2)) for r in rows])


if __name__ == "__main__":
    main()
