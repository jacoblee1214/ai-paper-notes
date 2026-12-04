"""BIG-bench 공개 점수(scores_*.json)로 §4 메타 분석 일부를 다시 계산한다(난수 없음).

입력: ../data/bigbench_scores/<과제>/scores_<모델>.json (BIG-G T=0, GPT, PaLM, Gopher),
      ../data/wei_137_blog.html (Wei 2022 블로그 "137 emergent abilities"의 BIG-Bench 67개 목록)
실행: OMP_NUM_THREADS=1 python3 -I bigbench_meta.py  ->  bigbench_meta_results.json
"""
import collections
import glob
import html
import json
import math
import os
import re

import numpy as np
from scipy.stats import binomtest, fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
R = {}

# ---------------- 점수 읽기
S = {}   # S[task][model_key] = (family, params, scores)
for f in glob.glob(os.path.join(DATA, "bigbench_scores", "*", "scores_*.json")):
    task = f.split(os.sep)[-2]
    try:
        d = json.load(open(f))
    except Exception:
        continue
    m = d["model"]
    S.setdefault(task, {})[os.path.basename(f)] = ("BIG-G" if m["model_family"].startswith("BIG-G") else m["model_family"], m.get("total_params") or m.get("non_embedding_params"), d["scores"])
R["n_tasks_with_scores"] = len(S)
R["n_score_files"] = sum(len(v) for v in S.values())
R["families"] = dict(collections.Counter(v[0] for t in S.values() for v in t.values()))

# ---------------- Q1: Wei 블로그의 BIG-Bench 67개 과제와 선호 지표
t = open(os.path.join(DATA, "wei_137_blog.html"), errors="ignore").read()
t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
t = html.unescape(re.sub(r"<[^>]+>", "\n", t)); t = re.sub(r"\n\s*\n+", "\n", t)
seg = t[t.find("(67 tasks)"):]
seg = seg[:seg.find("MMLU\n")]
fam_tasks, cur = {}, None
for line in [l.strip() for l in seg.split("\n")]:
    m = re.match(r"^(GPT-3 13B|GPT-3 175B|LaMDA 137B|PaLM 8B|PaLM 64B|PaLM 540B) \((\d+) tasks?\):?$", line)
    if m:
        cur = m.group(1); fam_tasks[cur] = []; continue
    if cur and line and line != ",":
        name = line.strip(", ")
        if name: fam_tasks[cur].append(name)
R["wei_counts"] = {k: len(v) for k, v in fam_tasks.items()}
R["wei_total"] = sum(len(v) for v in fam_tasks.values())
fold = lambda n: n.replace(" ", "_").replace("-", "_")
pref_of = {}
for task, ms in S.items():
    c = collections.Counter(s["preferred_score"] for (_, _, sc) in ms.values() for s in sc if s.get("preferred_score"))
    if c: pref_of[task] = c
wei_rows, missing = [], []
for fam, names in fam_tasks.items():
    for n in names:
        k = fold(n)
        if k not in pref_of:
            missing.append(n); continue
        wei_rows.append((fam, n, pref_of[k].most_common(1)[0][0]))
R["wei_missing_in_downloaded"] = missing
cnt = collections.Counter(p for _, _, p in wei_rows)
R["wei_preferred_metric_counts"] = dict(cnt.most_common())
R["wei_n_matched"] = len(wei_rows)
R["wei_paper_fig5c"] = dict(multiple_choice_grade=51, exact_str_match=11, bleu=2, normalized_aggregate_score=3, total=67)
top2 = cnt["multiple_choice_grade"] + cnt["exact_str_match"]
R["wei_top2_share"] = round(top2 / max(1, len(wei_rows)), 4)

# 전체 과제의 기저율: 과제별 선호 지표
base = collections.Counter(c.most_common(1)[0][0] for c in pref_of.values())
n_all = sum(base.values()); top2_all = base["multiple_choice_grade"] + base["exact_str_match"]
R["all_tasks_preferred_metric_counts"] = dict(base.most_common(12))
R["all_tasks_top2_share"] = round(top2_all / n_all, 4)
bt = binomtest(top2, len(wei_rows), top2_all / n_all, alternative="greater")
R["binom_top2_vs_base"] = dict(k=top2, n=len(wei_rows), p0=round(top2_all / n_all, 4), p_value=float(f"{bt.pvalue:.3g}"))
em = {r[1] for r in wei_rows}
other_top2 = sum(1 for k, c in pref_of.items() if c.most_common(1)[0][0] in ("multiple_choice_grade", "exact_str_match") and k.replace("_", " ") not in em)
other_n = n_all - len(wei_rows)
R["fisher_emergent_vs_other_top2"] = dict(table=[[top2, len(wei_rows) - top2], [other_top2, other_n - other_top2]],
                                          p_value=float(f"{fisher_exact([[top2, len(wei_rows) - top2], [other_top2, other_n - other_top2]])[1]:.3g}"))

# ---------------- Q2: 창발 점수(식 1)
def es(y):
    y = np.asarray(y, float); d2 = np.diff(y) ** 2; m = np.median(d2)
    if m == 0:
        return float("inf") if y.max() > y.min() else 0.0
    return float(np.sign(np.argmax(y) - np.argmin(y)) * (y.max() - y.min()) / math.sqrt(m))

curves = {}   # (task, subtask, shots, metric, family) -> sorted [(params, y)]
for task, ms in S.items():
    for fn, (fam, par, sc) in ms.items():
        if fam == "BIG-G" and "T=0" not in fn:
            continue
        for s in sc:
            for met, v in s["score_dict"].items():
                if isinstance(v, (int, float)) and math.isfinite(v) and par:
                    curves.setdefault((task, s["subtask_description"], s["number_of_shots"], met, fam), []).append((par, float(v)))
byplot = collections.defaultdict(list)
for key, pts in curves.items():
    pts = sorted(pts)
    if len(pts) < 4:
        continue
    byplot[key[3]].append((es([p[1] for p in pts]), key, len(pts)))
rows = []
for met, lst in byplot.items():
    sc = np.array([a for a, _, _ in lst]); fin = sc[np.isfinite(sc)]
    rows.append(dict(metric=met, n_curves=len(lst), n_inf=int((~np.isfinite(sc)).sum()),
                     median=round(float(np.median(fin)), 2) if len(fin) else None, p95=round(float(np.percentile(fin, 95)), 2) if len(fin) else None,
                     max_finite=round(float(fin.max()), 1) if len(fin) else None, n_ge10=int((sc >= 10).sum()), n_ge20=int((sc >= 20).sum())))
rows.sort(key=lambda r: -r["n_ge10"])
pref_names = {k for c in pref_of.values() for k in c}
R["n_preferred_metric_names_all_scores"] = len(pref_names)
R["n_preferred_metric_names_task_mode"] = len(base)
pr = [r for r in rows if r["metric"] in pref_names]
R["preferred_metrics_with_curves"] = len(pr)
R["preferred_metrics_with_any_ge10"] = sum(1 for r in pr if r["n_ge10"] > 0)
R["preferred_metrics_with_any_ge20"] = sum(1 for r in pr if r["n_ge20"] > 0)
R["preferred_metrics_with_any_ge50"] = sum(1 for r in pr if (r["max_finite"] or 0) >= 50 or r["n_inf"] > 0)
R["preferred_metrics_inf_share"] = {r["metric"]: round(r["n_inf"] / r["n_curves"], 3) for r in pr if r["n_inf"] > 0.2 * r["n_curves"]}
R["emergence_score_by_metric_top15"] = rows[:15]
R["emergence_score_n_metrics"] = len(rows)
R["emergence_score_n_metrics_with_any_ge10"] = sum(1 for r in rows if r["n_ge10"] > 0)
R["emergence_score_n_metrics_with_any_ge20"] = sum(1 for r in rows if r["n_ge20"] > 0)
R["n_task_metric_family_triplets"] = len({(k[0], k[3], k[4]) for k in curves})
R["n_task_metric_family_triplets_with_curve"] = len({(k[0], k[3], k[4]) for k, p in curves.items() if len(p) >= 4})

# ---------------- Q3: 그림 6 재계산 (BIG-G, 같은 과제의 다지선다 정확도 대 Brier 점수)
def curve(task, shots, metric, fam="BIG-G", sub=None):
    out = []
    for (t, sd, sh, met, fa), pts in curves.items():
        if t == task and sh == shots and met == metric and fa == fam and (sub is None or sd == sub):
            out.append((sd, sorted(pts)))
    return out
F6 = {}
brier_names = sorted({k[3] for k in curves if "brier" in k[3].lower()})
R["brier_metric_names_seen"] = brier_names[:8]
for task in ("irony_identification", "logical_args", "sports_understanding", "swahili_english_proverbs"):
    for shots in (2, 3):
        a = curve(task, shots, "multiple_choice_grade")
        b = curve(task, shots, "calibration_multiple_choice_brier_score")
        if a and b:
            ya = [p[1] for p in a[0][1]]; yb = [p[1] for p in b[0][1]]
            F6[f"{task},shots={shots}"] = dict(n_models=len(ya), params=[p[0] for p in a[0][1]], mcg=[round(v, 3) for v in ya], brier=[round(v, 3) for v in yb],
                                               es_mcg=round(es(ya), 2), es_neg_brier=round(es([-v for v in yb]), 2),
                                               last2_share_mcg=round((ya[-1] - ya[-3]) / (max(ya) - min(ya)), 2) if max(ya) > min(ya) else None,
                                               last2_share_neg_brier=round((-yb[-1] + yb[-3]) / (max(-np.array(yb)) - min(-np.array(yb))), 2) if max(yb) > min(yb) else None)
R["fig6_recompute_BIG-G_T0"] = F6

# ---------------- Q4: 같은 (과제, 하위과제, 샷)의 BIG-G 곡선에서 MCG 창발 점수와 -Brier 창발 점수가 함께 움직이는가
from scipy.stats import spearmanr
pairs = []
for (t, sd, sh, met, fa), pts in curves.items():
    if met == "multiple_choice_grade" and fa == "BIG-G" and len(pts) >= 8:
        kb = (t, sd, sh, "calibration_multiple_choice_brier_score", fa)
        if kb in curves and len(curves[kb]) >= 8:
            pairs.append((es([p[1] for p in sorted(pts)]), es([-p[1] for p in sorted(curves[kb])]), t, sh))
pa = np.array([(a, b) for a, b, _, _ in pairs]) if pairs else np.zeros((0, 2))
fin = np.isfinite(pa).all(axis=1) if len(pa) else np.array([], bool)
top = pa[:, 0] >= np.quantile(pa[fin, 0], 0.9) if len(pa) else np.array([], bool)
R["mcg_vs_brier_BIG-G"] = dict(n_pairs=len(pairs), n_finite=int(fin.sum()),
                               spearman_es=round(float(spearmanr(pa[fin, 0], pa[fin, 1])[0]), 3) if fin.sum() > 3 else None,
                               median_es_mcg=round(float(np.median(pa[fin, 0])), 2), median_es_neg_brier=round(float(np.median(pa[fin, 1])), 2),
                               mcg_top10pct_threshold=round(float(np.quantile(pa[fin, 0], 0.9)), 2),
                               top10pct_median_es_neg_brier=round(float(np.median(pa[fin & top, 1])), 2),
                               top10pct_share_with_brier_es_below_mcg=round(float((pa[fin & top, 1] < pa[fin & top, 0]).mean()), 3),
                               top10pct_share_neg_brier_below_linear=round(float((pa[fin & top, 1] < 11).mean()), 3),
                               top5_mcg=[[round(a, 1), round(b, 1), t, sh] for a, b, t, sh in sorted(pairs, reverse=True)[:5]])
# Wei 목록의 LaMDA 8개 과제 (BIG-G로 대체) 의 MCG 대 -Brier, 샷별
LM = {}
for n in fam_tasks.get("LaMDA 137B", []):
    task = fold(n)
    for (t, sd, sh, met, fa), pts in curves.items():
        if t == task and fa == "BIG-G" and met == "multiple_choice_grade" and len(pts) >= 8:
            kb = (t, sd, sh, "calibration_multiple_choice_brier_score", fa)
            if kb in curves:
                LM[f"{task}|{sh}shot"] = dict(es_mcg=round(es([p[1] for p in sorted(pts)]), 1), es_neg_brier=round(es([-p[1] for p in sorted(curves[kb])]), 1))
R["wei_lamda8_mcg_vs_brier"] = LM

# ---------------- Q5: simple_arithmetic (GPT-3 8개 크기, 문항 100개)
SA = {}
if "simple_arithmetic" in S:
    for fn, (fam, par, sc) in sorted(S["simple_arithmetic"].items(), key=lambda kv: kv[1][1] or 0):
        if fam != "GPT":
            continue
        for s in sc:
            m = re.search(r"on (\d) digits", s["subtask_description"])
            if m and "exact_str_match" in s["score_dict"]:
                SA.setdefault(f"shots={s['number_of_shots']},digits={m.group(1)}", []).append((par, s["score_dict"]["exact_str_match"]))
R["simple_arithmetic_GPT3_exact_match"] = {k: dict(params=[p for p, _ in v], acc=[a for _, a in v], es=round(es([a for _, a in v]), 1)) for k, v in sorted(SA.items())}
json.dump(R, open(os.path.join(HERE, "bigbench_meta_results.json"), "w"), indent=1, ensure_ascii=False)
for k in ("n_tasks_with_scores", "n_score_files", "wei_counts", "wei_total", "wei_n_matched", "wei_missing_in_downloaded", "wei_preferred_metric_counts", "wei_top2_share", "all_tasks_top2_share", "binom_top2_vs_base", "fisher_emergent_vs_other_top2", "emergence_score_n_metrics", "emergence_score_n_metrics_with_any_ge10", "n_task_metric_family_triplets"):
    print(k, R[k])
