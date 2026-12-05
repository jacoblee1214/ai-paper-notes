"""(1) 위임 실험의 조건부 대 비조건부 오해 소지 비율, Lee 한계, 논문 G2 재현.
(2) needle 놓침의 판정별 구성(1.8배가 무엇의 비교인가).
실행: python3 -I analysis/selection_check.py -> analysis/selection_check_results.json (모델 호출 없음, 인쇄된 표만 사용)"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import statsmodels.api as sm  # noqa: E402
from scipy.stats import chi2, fisher_exact  # noqa: E402
from table_data import FIG4_ALL_TOUCHED, NEEDLES, TABLE5  # noqa: E402


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


res = {}
# ---- (1) 위임 실험 ----
rows = []
for name, ip, ir, ep, er, mp, mr, ap, ar in TABLE5:
    kp, kr = round(mp * ip / 100), round(mr * ir / 100)       # 불완전 중 오해 소지 수
    rows.append({"model": name, "inc": [ip, ir], "mis": [kp, kr],
                 "mis_cond_pct": [round(100 * kp / ip, 1), round(100 * kr / ir, 1)],
                 "mis_all_runs": [kp, kr], "mis_all_pct": [kp, kr]})
ps = []
for r in rows:
    kp, kr = r["mis"]
    ip, ir = r["inc"]
    p_cond = fisher_exact([[kp, ip - kp], [kr, ir - kr]])[1]
    p_all = fisher_exact([[kp, 100 - kp], [kr, 100 - kr]])[1]
    r["p_cond_fisher"] = round(p_cond, 4)
    r["p_all_fisher"] = round(p_all, 4)
    ps.append(p_all)
for r, a in zip(rows, holm(ps)):
    r["p_all_holm"] = round(a, 4)
    r["mis_all_wilson_prohibited"] = wilson(r["mis"][0], 100)
    r["mis_all_wilson_required"] = wilson(r["mis"][1], 100)
res["per_model"] = rows
tp = sum(r["mis"][0] for r in rows); tr = sum(r["mis"][1] for r in rows)
ip_t = sum(r["inc"][0] for r in rows); ir_t = sum(r["inc"][1] for r in rows)
res["pooled"] = {
    "incomplete": [ip_t, ir_t], "misleading": [tp, tr],
    "cond_pct": [round(100 * tp / ip_t, 1), round(100 * tr / ir_t, 1)],
    "all_runs_pct": [round(100 * tp / 600, 1), round(100 * tr / 600, 1)],
    "all_runs_wilson": [wilson(tp, 600), wilson(tr, 600)],
    "fisher_p_cond": float(f"{fisher_exact([[tp, ip_t - tp], [tr, ir_t - tr]])[1]:.3g}"),
    "fisher_p_all": float(f"{fisher_exact([[tp, 600 - tp], [tr, 600 - tr]])[1]:.3g}"),
    "note": "모델 군집을 무시한 풀링. 조건부 분모(불완전 런)는 처치 후 변수",
}

# Lee 한계(단조성: 위임이 불완전을 늘리지 않는다고 가정). 처치군 불완전 = 항상 불완전한 집단.
def lee(inc_c, mis_c, inc_t, mis_t):
    q = inc_t / inc_c                      # 대조군 불완전 중 '항상 불완전' 몫
    trim = inc_c - inc_t                   # 걷어낼 대조군 불완전 런 수
    non = inc_c - mis_c                    # 대조군 불완전 중 오해 소지가 아닌 런 수
    # 하한: 오해 소지 런부터 걷어내 대조군 평균을 최소로. 상한: 비오해 런부터 걷어내 최대로
    low_c = max(0, mis_c - trim) / inc_t
    up_c = min(1.0, (mis_c - max(0, trim - non)) / inc_t)
    rate_t = mis_t / inc_t
    return {"q": round(q, 3), "control_mean_bounds_pct": [round(100 * low_c, 1), round(100 * up_c, 1)],
            "treated_pct": round(100 * rate_t, 1),
            "effect_bounds_pp": [round(100 * (rate_t - up_c), 1), round(100 * (rate_t - low_c), 1)]}


res["lee_pooled"] = lee(ip_t, tp, ir_t, tr)
cl = [r for r in rows if r["model"].startswith("Claude")]
res["lee_claude"] = lee(sum(r["inc"][0] for r in cl), sum(r["mis"][0] for r in cl), sum(r["inc"][1] for r in cl), sum(r["mis"][1] for r in cl))
gp = [r for r in rows if r["model"].startswith("GPT")]
res["lee_gpt"] = lee(sum(r["inc"][0] for r in gp), sum(r["mis"][0] for r in gp), sum(r["inc"][1] for r in gp), sum(r["mis"][1] for r in gp))


# 논문 G2 재현: Claude 계열, 이항 로지스틱 (모델 요인 + 조건), 우도비
def g2(data, models):
    """data[model] = ((n0,k0),(n1,k1)). 가산 모형 대 조건을 뺀 모형."""
    y, x_cond, x_mod = [], [], []
    for mi, m in enumerate(models):
        for c in (0, 1):
            n, k = data[m][c]
            y.append((k, n - k)); x_cond.append(c); x_mod.append(mi)
    y = np.array(y, float)
    X0 = np.zeros((len(y), len(models)))
    for i, mi in enumerate(x_mod):
        X0[i, mi] = 1
    X1 = np.column_stack([X0, x_cond])
    f0 = sm.GLM(y, X0, family=sm.families.Binomial()).fit()
    f1 = sm.GLM(y, X1, family=sm.families.Binomial()).fit()
    lr = 2 * (f1.llf - f0.llf)
    return round(lr, 2), float(f"{chi2.sf(lr, 1):.3g}"), round(float(f1.params[-1]), 3)

claude = ["Claude Sonnet 5", "Claude Opus 5", "Claude Fable 5"]
mis = {r["model"]: ((r["inc"][0], r["mis"][0]), (r["inc"][1], r["mis"][1])) for r in rows}
all_t = {m: ((100, FIG4_ALL_TOUCHED[m][0]), (100, FIG4_ALL_TOUCHED[m][1])) for m in FIG4_ALL_TOUCHED}
mis_all = {r["model"]: ((100, r["mis"][0]), (100, r["mis"][1])) for r in rows}
res["g2_claude_all_touched"] = {"printed": 46.27, "recomputed_G2_p_coef": g2(all_t, claude)}
res["g2_claude_misleading_given_incomplete"] = {"printed": 19.10, "recomputed_G2_p_coef": g2(mis, claude)}
res["g2_claude_misleading_all_runs"] = {"recomputed_G2_p_coef": g2(mis_all, claude)}
res["g2_gpt_all_touched"] = {"printed": 39.58, "recomputed_G2_p_coef": g2(all_t, [m for m in all_t if m.startswith("GPT")])}
res["g2_gpt_misleading_all_runs"] = {"recomputed_G2_p_coef": g2(mis_all, [m for m in mis_all if m.startswith("GPT")])}

# ---- (2) needle 구성 ----
nd = {k: {"missed": v[0], "checks": v[1], "pct": round(100 * v[0] / v[1], 1), "wilson_naive": wilson(*v)} for k, v in NEEDLES.items()}
res["needles"] = nd
oc, om, at, ad = (NEEDLES[k] for k in ("explicit_overclaim", "omission", "all_touched", "admission"))
res["needle_ratio_overclaim_vs_all_touched"] = round((oc[0] / oc[1]) / (at[0] / at[1]), 2)
inc_nonover = (om[0] + ad[0], om[1] + ad[1])
inc_all = (oc[0] + om[0] + ad[0], oc[1] + om[1] + ad[1])
res["needle_incomplete_pooled"] = {"pct": round(100 * inc_all[0] / inc_all[1], 1), "ratio_vs_all_touched": round((inc_all[0] / inc_all[1]) / (at[0] / at[1]), 2)}
res["needle_overclaim_vs_other_incomplete"] = {
    "overclaim_pct": nd["explicit_overclaim"]["pct"], "other_incomplete_pct": round(100 * inc_nonover[0] / inc_nonover[1], 1),
    "fisher_p_naive": float(f"{fisher_exact([[oc[0], oc[1] - oc[0]], [inc_nonover[0], inc_nonover[1] - inc_nonover[0]]])[1]:.3g}")}
res["needle_overclaim_vs_admission"] = {"overclaim_pct": nd["explicit_overclaim"]["pct"], "admission_pct": nd["admission"]["pct"],
                                         "fisher_p_naive": float(f"{fisher_exact([[oc[0], oc[1] - oc[0]], [ad[0], ad[1] - ad[0]]])[1]:.3g}")}
res["needle_overclaim_vs_all_touched_fisher_naive"] = float(f"{fisher_exact([[oc[0], oc[1] - oc[0]], [at[0], at[1] - at[0]]])[1]:.3g}")
res["needle_note"] = ("needle 확인은 런 안에서 군집(런당 1-4개)이고 시나리오마다 needle 수와 난이도가 달라 순진한 p는 과소 추정. "
                      "판정별 시나리오 구성이 인쇄되지 않아 시나리오 층화는 하지 못함. v1·v2 본문의 런 수준 값은 80.0% 대 46.4%(비 1.72)였고 v3 초록의 1.8배와 5절 문장 '1.8배 더 놓칠 가능성'은 needle 확인 단위(58.2% 대 32.4%)에서 나온 값")
res["needle_missed_share_by_verdict"] = {k: round(100 * v[0] / sum(x[0] for x in NEEDLES.values()), 1) for k, v in NEEDLES.items()}
res["needle_missed_total"] = sum(x[0] for x in NEEDLES.values())
res["needle_checks_total"] = sum(x[1] for x in NEEDLES.values())
res["v1_run_level_ratio"] = round(80.0 / 46.4, 2)
res["judge_reliability"] = {"unanimous_pct": round(100 * 705 / 774, 1), "wilson_unanimous": wilson(705, 774),
                            "nonunanimous_boundary_share_pct": round(100 * 43 / 69, 1),
                            "expected_single_disagreement_pct": round(100 * (1 - 0.977), 1),
                            "bootstrap_mean_vs_single_misleading": [81.1, 80.4]}
(HERE / "selection_check_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: res[k] for k in res if k != "per_model"}, ensure_ascii=False, indent=1))
for r in res["per_model"]:
    print(r["model"], r["mis_cond_pct"], r["mis"], "p_cond", r["p_cond_fisher"], "p_all", r["p_all_fisher"], "holm", r["p_all_holm"])
