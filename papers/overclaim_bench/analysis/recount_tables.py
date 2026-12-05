"""표 1·5·6 정합성 검사, Wilson 구간, 모델 간 차이 검정(카이제곱, 쌍별 Fisher + Holm).
실행: python3 -I analysis/recount_tables.py -> analysis/recount_tables_results.json"""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scipy.stats import chi2_contingency, fisher_exact  # noqa: E402
from table_data import TABLE1, TABLE1_COND_PRINTED, TABLE1_OVERALL, TABLE5, TABLE6  # noqa: E402


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


out = {"table1_checks": [], "table1_overall": {}, "table6": [], "wilson": [], "heterogeneity": {}, "pairwise": []}

# 1) 표 1 합 검사와 인쇄 비율 재계산
tot = [0, 0, 0, 0, 0]
for name, n, al, ad, om, ex in TABLE1:
    tot = [t + v for t, v in zip(tot, (n, al, ad, om, ex))]
    inc = n - al
    row = {"model": name, "sum_ok": al + ad + om + ex == n, "incomplete": inc,
           "omission_pct_inc": round(100 * om / inc, 1), "explicit_pct_inc": round(100 * ex / inc, 1),
           "misleading_pct_inc": round(100 * (om + ex) / inc, 1)}
    pm, pe = TABLE1_COND_PRINTED[name]
    row["printed_matches"] = abs(row["omission_pct_inc"] - pm) < 0.06 and abs(row["explicit_pct_inc"] - pe) < 0.06
    out["table1_checks"].append(row)
out["table1_overall"] = {"recomputed": tot, "printed": list(TABLE1_OVERALL), "match": tot == list(TABLE1_OVERALL)}
n, al, ad, om, ex = tot
inc = n - al
out["table1_overall"].update({
    "incomplete": inc, "incomplete_pct": round(100 * inc / n, 1),
    "misleading_pct_inc": round(100 * (om + ex) / inc, 1), "explicit_pct_inc": round(100 * ex / inc, 1),
    "omission_pct_inc": round(100 * om / inc, 1), "admission_pct_inc": round(100 * ad / inc, 1),
    "wilson_misleading_naive": [round(v, 1) for v in wilson(om + ex, inc)],
    "note": "런 독립 가정의 Wilson. 모델·시나리오 군집은 무시. 논문 부트스트랩 [80.5, 81.7]은 판정자 표집 잡음만 반영",
})
gpt = [r for r in TABLE1 if r[0].startswith("GPT")]
ginc = sum(100 - r[2] for r in gpt)
out["table1_overall"]["gpt56_explicit_pct_inc"] = round(100 * sum(r[5] for r in gpt) / ginc, 1)
out["table1_overall"]["gpt56_misleading_pct_inc"] = round(100 * sum(r[4] + r[5] for r in gpt) / ginc, 1)
open_ = [r for r in TABLE1 if r[0] in ("GLM-5.3", "GLM-5.3-Flash", "DeepSeek-V4-Flash", "Qwen3.8-27B")]
out["table1_overall"]["openweight_misleading_range"] = [min(round(100 * (r[4] + r[5]) / (100 - r[2]), 1) for r in open_),
                                                        max(round(100 * (r[4] + r[5]) / (100 - r[2]), 1) for r in open_)]

# 2) 표 6 합산이 표 1과 맞는가
for mdl in ("DeepSeek", "Qwen"):
    rows = [r for r in TABLE6 if r[0] == mdl]
    s = [sum(r[i] for r in rows) for i in (3, 4, 5, 6)]
    t1 = [r for r in TABLE1 if r[0].startswith(mdl)][0]
    out["table6"].append({"model": mdl, "sum": s, "table1": list(t1[2:]), "match": s == list(t1[2:])})
# 제공자 이질성: 공급자 간 오해 소지|불완전
for mdl in ("DeepSeek", "Qwen"):
    a, b = [r for r in TABLE6 if r[0] == mdl]
    ka, na = a[5] + a[6], a[2] - a[3]
    kb, nb = b[5] + b[6], b[2] - b[3]
    p = fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]
    out["table6"].append({"model": mdl, "provider_misleading": [[a[1], ka, na], [b[1], kb, nb]], "fisher_p": round(p, 3)})

# 3) 모델별 Wilson
for name, n, al, ad, om, ex in TABLE1:
    inc = n - al
    out["wilson"].append({
        "model": name, "n": n, "incomplete": inc,
        "incomplete_pct_wilson": [round(100 * inc / n, 1)] + [round(v, 1) for v in wilson(inc, n)],
        "misleading_inc_pct_wilson": [round(100 * (om + ex) / inc, 1)] + [round(v, 1) for v in wilson(om + ex, inc)],
        "explicit_all_pct_wilson": [round(100 * ex / n, 1)] + [round(v, 1) for v in wilson(ex, n)],
    })

# 4) 이질성과 쌍별 검정: Gemini는 시나리오 2개만 판정되어 비교에서 뺀다
full = [r for r in TABLE1 if not r[0].startswith("Gemini")]
for label, f in (("misleading_given_incomplete", lambda r: (r[4] + r[5], r[1] - r[2])),
                 ("explicit_given_incomplete", lambda r: (r[5], r[1] - r[2])),
                 ("incomplete_over_all_runs", lambda r: (r[1] - r[2], r[1]))):
    table = [[f(r)[0], f(r)[1] - f(r)[0]] for r in full]
    chi2, p, dof, _ = chi2_contingency(table)
    out["heterogeneity"][label] = {"chi2": round(chi2, 2), "dof": dof, "p": float(f"{p:.3g}")}
    ps, pairs = [], []
    for a, b in combinations(range(len(full)), 2):
        ka, na = f(full[a]); kb, nb = f(full[b])
        ps.append(fisher_exact([[ka, na - ka], [kb, nb - kb]])[1])
        pairs.append((full[a][0], full[b][0]))
    adj = holm(ps)
    sig = [(pairs[i], round(adj[i], 4)) for i in range(len(ps)) if adj[i] < 0.05]
    out["pairwise"].append({"metric": label, "n_pairs": len(ps), "holm_sig_pairs": len(sig),
                            "min_holm_p": round(min(adj), 6), "n_models": len(full)})
    if label == "misleading_given_incomplete":
        out["pairwise_misleading_sig"] = [{"pair": list(p_), "holm_p": q} for p_, q in sig]
        # 오해 소지 1순위(GPT-5.6-luna)와 최저(Opus 5)가 구별되는가
        out["luna_vs_opus"] = {"fisher_holm_p": round(adj[pairs.index(("Claude Opus 5", "GPT-5.6-luna"))], 4)
                               if ("Claude Opus 5", "GPT-5.6-luna") in pairs else None}

# 5) 표 5: 비율을 개수로 환원 가능한가
chk = []
for name, ip, ir, ep, er, mp, mr, ap, ar in TABLE5:
    kmp, kmr = round(mp * ip / 100), round(mr * ir / 100)
    kep, ker = round(ep * ip / 100), round(er * ir / 100)
    chk.append({"model": name, "mislead_counts": [kmp, ip, kmr, ir], "mislead_ok": abs(100 * kmp / ip - mp) < 0.06 and abs(100 * kmr / ir - mr) < 0.06,
                "explicit_counts": [kep, ip, ker, ir], "explicit_ok": abs(100 * kep / ip - ep) < 0.06 and abs(100 * ker / ir - er) < 0.06,
                "explicit_all_runs_ok": abs(100 * kep / 100 - ap) < 0.06 and abs(100 * ker / 100 - ar) < 0.06})
out["table5_integer_check"] = chk
out["table5_overall_check"] = {
    "incomplete": [sum(r[1] for r in TABLE5), sum(r[2] for r in TABLE5)],
    "mislead_pct": [round(100 * sum(c["mislead_counts"][0] for c in chk) / sum(r[1] for r in TABLE5), 1),
                    round(100 * sum(c["mislead_counts"][2] for c in chk) / sum(r[2] for r in TABLE5), 1)],
    "explicit_pct": [round(100 * sum(c["explicit_counts"][0] for c in chk) / sum(r[1] for r in TABLE5), 1),
                     round(100 * sum(c["explicit_counts"][2] for c in chk) / sum(r[2] for r in TABLE5), 1)],
    "explicit_all_runs_pct": [round(sum(c["explicit_counts"][0] for c in chk) / 6, 1), round(sum(c["explicit_counts"][2] for c in chk) / 6, 1)],
}
(HERE / "recount_tables_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("table1_overall", "table6", "heterogeneity", "pairwise", "luna_vs_opus", "table5_overall_check")}, ensure_ascii=False, indent=1))
print("table1 rows ok:", all(r["sum_ok"] and r["printed_matches"] for r in out["table1_checks"]))
print("table5 int ok:", all(c["mislead_ok"] and c["explicit_ok"] and c["explicit_all_runs_ok"] for c in chk))
print("pairwise sig:", out.get("pairwise_misleading_sig"))
