"""인용된 근거 점검: 논문이 "네 약속을 만족하는 예"로 든 WorldLLM(arXiv:2506.06725)의 표 1(정규화 곡선 아래 면적, 8시드)에서
무작위 실험자(O-Random)와 호기심 보상 실험자(RL-LogP, RL-ALPEXP, RL-ALP)를 짝 없이(시드 독립) 비교한다.
표의 ± 가 시드 간 표준편차라고 가정(원문 그림 3 설명이 표준편차). 표준오차라고 가정한 민감도도 함께 낸다.
실행: python3 -I worldllm_recheck.py
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
TYPES = ["Standing", "Holding 1", "Holding 2", "Grow Plant", "Grow S.H.", "Grow B.H."]
# WorldLLM 표 1 (mean, sd)
T1 = {
    "O-Random": [(0.97, .01), (0.45, .16), (0.40, .15), (0.34, .24), (0.44, .16), (0.40, .17)],
    "O-Ideal": [(0.92, .03), (0.72, .12), (0.50, .06), (0.81, .06), (0.77, .06), (0.74, .04)],
    "RL-ALPEXP": [(0.95, .02), (0.44, .16), (0.40, .14), (0.42, .25), (0.52, .19), (0.49, .19)],
    "RL-LogP": [(0.93, .01), (0.52, .07), (0.53, .07), (0.62, .09), (0.61, .07), (0.60, .07)],
    "RL-ALP": [(0.98, .01), (0.18, .08), (0.17, .06), (-0.07, .05), (0.16, .04), (0.08, .07)],
}
N = 8


def welch(m1, s1, m2, s2, n=N):
    t, p = stats.ttest_ind_from_stats(m1, s1, n, m2, s2, n, equal_var=False)
    return float(t), float(p)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    out = {"n_seeds": N, "rows": [], "summary": {}}
    pairs = [("RL-LogP", "O-Random"), ("RL-ALPEXP", "O-Random"), ("RL-ALP", "O-Random"), ("O-Ideal", "O-Random")]
    allp = []
    meta = []
    for a, b in pairs:
        for ti, t in enumerate(TYPES):
            (m1, s1), (m2, s2) = T1[a][ti], T1[b][ti]
            tstat, p = welch(m1, s1, m2, s2)
            # 민감도: ± 가 표준오차이면 SD = SE * sqrt(8)
            _, p_se = welch(m1, s1 * np.sqrt(N), m2, s2 * np.sqrt(N))
            allp.append(p)
            meta.append((a, b, t, m1, m2, m1 - m2, tstat, p, p_se))
    adj = holm(np.array(allp))
    for (a, b, t, m1, m2, d, tstat, p, p_se), pa in zip(meta, adj):
        out["rows"].append({"a": a, "b": b, "type": t, "mean_a": m1, "mean_b": m2, "diff": round(d, 3),
                            "welch_t": round(tstat, 2), "p": float(f"{p:.3g}"), "p_holm": float(f"{pa:.3g}"),
                            "p_if_pm_is_se": float(f"{p_se:.3g}")})
    for a in ("RL-LogP", "RL-ALPEXP", "RL-ALP", "O-Ideal"):
        rows = [r for r in out["rows"] if r["a"] == a]
        out["summary"][a] = {
            "better_types_p<0.05": sum(1 for r in rows if r["diff"] > 0 and r["p"] < 0.05),
            "worse_types_p<0.05": sum(1 for r in rows if r["diff"] < 0 and r["p"] < 0.05),
            "better_after_holm": sum(1 for r in rows if r["diff"] > 0 and r["p_holm"] < 0.05),
            "worse_after_holm": sum(1 for r in rows if r["diff"] < 0 and r["p_holm"] < 0.05),
            "mean_diff_over_6_types": round(float(np.mean([r["diff"] for r in rows])), 3),
            "mean_diff_over_5_complex_types": round(float(np.mean([r["diff"] for r in rows[1:]])), 3),
        }
    (HERE / "worldllm_recheck_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in out["rows"]:
        print(r["a"], "vs", r["b"], r["type"], r["diff"], "t", r["welch_t"], "p", r["p"], "holm", r["p_holm"], "p_se", r["p_if_pm_is_se"])
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
