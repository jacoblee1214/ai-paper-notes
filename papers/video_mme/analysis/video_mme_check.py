"""Video-MME 재계산: 공개 문항 메타데이터(parquet 2,700문항), 자막 파일 목록, 논문 표 전사 값으로
규모, 표 2·5 산술, 정답 위치, 보기 길이 편향, 점수 구분 가능성, 리더보드 스냅샷을 다시 계산한다.
실행: OMP_NUM_THREADS=1 python3 analysis/video_mme_check.py   (numpy, scipy, pandas+pyarrow)
입력(gitignore): data/test-00000-of-00001.parquet, data/subtitle.zip
출력: analysis/video_mme_check_results.json
영상과 모델은 쓰지 않는다. 문항 원문은 결과 파일에 넣지 않는다(집계만)."""
import collections
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
df = pd.read_parquet(D / "test-00000-of-00001.parquet")
out = {}
z975 = stats.norm.ppf(0.975)
zb80 = stats.norm.ppf(0.8)


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def holm(pv):
    order = sorted(pv, key=pv.get)
    adj, mx = {}, 0.0
    for i, k in enumerate(order):
        mx = max(mx, min(1.0, (len(order) - i) * pv[k]))
        adj[k] = mx
    return adj


DUR = ["short", "medium", "long"]
# ------------------------------------------------------------ 1. 구조
n = len(df)
out["structure"] = {
    "n_questions": n,
    "n_videos": int(df.video_id.nunique()),
    "n_youtube_ids": int(df.videoID.nunique()),
    "questions_per_video": dict(collections.Counter(df.groupby("video_id").size())),
    "n_options_per_question": dict(collections.Counter(df.options.map(len))),
    "by_duration_questions": df.duration.value_counts().to_dict(),
    "by_duration_videos": df.groupby("duration").video_id.nunique().to_dict(),
    "by_domain": df.domain.value_counts().to_dict(),
    "n_sub_categories": int(df.sub_category.nunique()),
    "n_task_types": int(df.task_type.nunique()),
    "domain_x_duration": {d: {u: int(c) for u, c in g.duration.value_counts().items()} for d, g in df.groupby("domain")},
    "sub_category_videos_per_duration": {
        "min": int(df.groupby(["sub_category", "duration"]).video_id.nunique().min()),
        "max": int(df.groupby(["sub_category", "duration"]).video_id.nunique().max()),
        "sub_categories_not_10_per_duration": sorted(
            [f"{s}|{u}:{c}" for (s, u), c in df.groupby(["sub_category", "duration"]).video_id.nunique().items() if c != 10]
        ),
    },
    "task_by_duration": {t: {u: int(c) for u, c in g.duration.value_counts().items()} for t, g in df.groupby("task_type")},
}
PERC = ["Object Recognition", "Action Recognition", "Attribute Perception", "Spatial Perception", "Temporal Perception", "Counting Problem", "OCR Problems"]
REAS = ["Temporal Reasoning", "Spatial Reasoning", "Action Reasoning", "Object Reasoning"]
share = {}
for u in DUR:
    g = df[df.duration == u]
    share[u] = {
        "perception": float(g.task_type.isin(PERC).mean()),
        "reasoning": float(g.task_type.isin(REAS).mean()),
        "info_synopsis": float((g.task_type == "Information Synopsis").mean()),
    }
tc = pd.crosstab(df.task_type, df.duration)
chi, p, dof, _ = stats.chi2_contingency(tc.values)
out["task_mix_vs_duration"] = {"shares": share, "chi2": float(chi), "df": int(dof), "p": float(p),
                               "cramers_v": float(math.sqrt(chi / (n * (min(tc.shape) - 1))))}

# ------------------------------------------------------------ 2. 표 1·2 단어 수 점검
def strip_letter(s):
    return re.sub(r"^[A-D]\.\s*", "", s).strip()


def words(s):
    return len(s.split())


df["q_words"] = df.question.map(words)
df["opt_words"] = df.options.map(lambda o: sum(words(strip_letter(x)) for x in o))
df["ans_words"] = [words(strip_letter(o["ABCD".index(a)])) for o, a in zip(df.options, df.answer)]
paper_t2 = {"short": (11.5, 17.2, 4.0), "medium": (12.2, 20.6, 5.0), "long": (14.5, 31.0, 7.5), "all": (12.7, 22.9, 5.5)}
t2 = {}
for u in DUR + ["all"]:
    g = df if u == "all" else df[df.duration == u]
    t2[u] = {"recomputed": [round(float(g.q_words.mean()), 2), round(float(g.opt_words.mean()), 2), round(float(g.ans_words.mean()), 2)],
             "paper": list(paper_t2[u])}
# 보기 앞 글자("A.")를 한 단어로 센 변형
df["opt_words_lab"] = df.options.map(lambda o: sum(words(x) for x in o))
df["ans_words_lab"] = [words(o["ABCD".index(a)]) for o, a in zip(df.options, df.answer)]
for u in DUR + ["all"]:
    g = df if u == "all" else df[df.duration == u]
    t2[u]["recomputed_with_letter_label"] = [round(float(g.q_words.mean()), 2), round(float(g.opt_words_lab.mean()), 2), round(float(g.ans_words_lab.mean()), 2)]
    t2[u]["diff_paper_minus_with_label"] = [round(a - b, 2) for a, b in zip(t2[u]["paper"], t2[u]["recomputed_with_letter_label"])]
out["table2_words"] = t2
out["table1_qa_tokens_check"] = {u: {"recomputed_q_plus_options": round(float((df[df.duration == u].q_words + df[df.duration == u].opt_words).mean()), 2),
                                    "recomputed_q_plus_options_with_label": round(float((df[df.duration == u].q_words + df[df.duration == u].opt_words_lab).mean()), 2),
                                    "paper": v} for u, v in zip(DUR, (28.7, 32.8, 45.6))}
# 논문 표 1 평균 길이: 세 구간 단순 평균 대 표기 전체 평균
t1 = {"short": 80.7, "medium": 515.9, "long": 2466.7, "all_reported": 1017.9, "all_reported_v1": 1024.0}
out["table1_length_mean_check"] = {"equal_weight_mean_of_three": (80.7 + 515.9 + 2466.7) / 3, "reported_all_v3": 1017.9,
                                   "diff_s": 1017.9 - (80.7 + 515.9 + 2466.7) / 3, "n_equal_900_each": True,
                                   "total_hours_from_means": 900 * (80.7 + 515.9 + 2466.7) / 3 / 3600}

# ------------------------------------------------------------ 3. 자막 파일: 영상별 유무와 단어 수
zf = zipfile.ZipFile(D / "subtitle.zip")
sub_words = {}
for name in zf.namelist():
    if not name.endswith(".srt"):
        continue
    vid = Path(name).stem
    txt = zf.read(name).decode("utf-8", "ignore")
    body = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        body.append(re.sub(r"<[^>]+>", "", line))
    sub_words[vid] = len(" ".join(body).split())
vmap = df.drop_duplicates("videoID").set_index("videoID")[["duration", "domain"]]
has = pd.Series({v: (v in sub_words) for v in vmap.index})
vmap["has_sub"] = has
vmap["sub_words"] = pd.Series(sub_words)
out["subtitles"] = {
    "n_srt_files": len(sub_words),
    "n_matched_to_videos": int(vmap.has_sub.sum()),
    "n_unmatched_files": len([v for v in sub_words if v not in vmap.index]),
    "videos_with_subtitles_by_duration": vmap.groupby("duration").has_sub.sum().astype(int).to_dict(),
    "videos_without_by_domain_duration": {f"{d}|{u}": int((~g.has_sub).sum()) for (d, u), g in vmap.groupby(["domain", "duration"]) if (~g.has_sub).sum()},
    "mean_words_by_duration_(subtitled_only)": vmap[vmap.has_sub].groupby("duration").sub_words.mean().round(1).to_dict(),
    "mean_words_all_subtitled": float(vmap[vmap.has_sub].sub_words.mean()),
    "paper_table2_subtitles": {"short": 198.6, "medium": 1425.6, "long": 6515.6, "all": 3086.5},
    "implied_n_short_medium_from_all_3086.5": None,
}
# 논문의 전체 3086.5로부터 짧은/중간 자막 영상 수 역산 (긴 영상 300개 전부 자막)
tot_sub = 744
a = 3086.5 * tot_sub - 6515.6 * 300
ns = (1425.6 * 444 - a) / (1425.6 - 198.6)
out["subtitles"]["implied_n_short_medium_from_all_3086.5"] = {"short": ns, "medium": 444 - ns}

# ------------------------------------------------------------ 4. 표 4·5 산술
T4 = {  # 모델: (단, 중, 긴 w/o, w/ ... ) 순서 S_wo,S_w,M_wo,M_w,L_wo,L_w,O_wo,O_w  (논문 v3 표 4 전사)
    "Qwen-VL-Chat": (46.9, 47.3, 38.7, 40.4, 37.8, 37.9, 41.1, 41.9),
    "Qwen-VL-Max": (55.8, 57.6, 49.2, 48.9, 48.9, 47.0, 51.3, 51.2),
    "InternVL-Chat-V1.5": (60.2, 61.7, 46.4, 49.1, 45.6, 46.6, 50.7, 52.4),
    "Video-LLaVA": (45.3, 46.1, 38.0, 40.7, 36.2, 38.1, 39.9, 41.6),
    "ST-LLM": (45.7, 48.4, 36.8, 41.4, 31.3, 36.9, 37.9, 42.3),
    "ShareGPT4Video": (48.3, 53.6, 36.3, 39.3, 35.0, 37.9, 39.9, 43.6),
    "VideoChat2-Mistral": (48.3, 52.8, 37.0, 39.4, 33.2, 39.2, 39.5, 43.8),
    "Chat-UniVi-V1.5": (45.7, 51.2, 40.3, 44.6, 35.8, 41.8, 40.6, 45.9),
    "VITA-1.5": (67.0, 69.9, 54.2, 55.7, 47.1, 50.4, 56.1, 58.7),
    "VITA-1.0": (65.9, 70.4, 52.9, 56.2, 48.6, 50.9, 55.8, 59.2),
    "LLaVA-NeXT-Video": (61.7, 65.1, 50.1, 52.2, 44.3, 47.2, 52.0, 54.9),
    "VILA-1.5": (68.1, 68.9, 58.1, 57.4, 50.8, 52.0, 59.0, 59.4),
    "GPT-4V": (70.5, 73.2, 55.8, 59.7, 53.5, 56.9, 59.9, 63.3),
    "GPT-4o": (80.0, 82.8, 70.3, 76.6, 65.3, 72.1, 71.9, 77.2),
    "Gemini 1.5 Flash": (78.8, 79.8, 68.8, 74.7, 61.1, 68.8, 70.3, 75.0),
    "Gemini 1.5 Pro": (81.7, 84.5, 74.3, 81.0, 67.4, 77.4, 75.0, 81.3),
}
rowchk = {}
for m, v in T4.items():
    wo = (v[0] + v[2] + v[4]) / 3
    w = (v[1] + v[3] + v[5]) / 3
    rowchk[m] = {"mean3_wo": round(wo, 2), "reported_wo": v[6], "diff_wo": round(v[6] - wo, 2),
                 "mean3_w": round(w, 2), "reported_w": v[7], "diff_w": round(v[7] - w, 2)}
bad = {m: r for m, r in rowchk.items() if abs(r["diff_wo"]) > 0.15 or abs(r["diff_w"]) > 0.15}
out["table4_overall_equals_mean_of_durations"] = {"rows": rowchk, "n_rows": len(T4), "rows_outside_rounding_0.15": bad}

# 표 5 (Gemini 1.5 Pro): 도메인별 퍼센트, 열 순서 Knowledge, Film, Sports, Artistic, Life, Multilingual, Overall
DOM = ["Knowledge", "Film & Television", "Sports Competition", "Artistic Performance", "Life Record", "Multilingual"]
T5 = {
    ("short", "frames"): [78.3, 80.8, 76.7, 86.7, 88.1, 76.7, 81.7],
    ("short", "subs"): [83.3, 86.7, 79.3, 87.6, 86.6, 86.7, 84.5],
    ("short", "audio"): [81.4, 87.5, 78.7, 86.7, 85.6, 86.7, 83.6],
    ("medium", "frames"): [70.2, 81.2, 68.7, 84.3, 73.4, 87.5, 74.3],
    ("medium", "subs"): [83.3, 84.9, 76.2, 85.3, 76.8, 83.3, 81.0],
    ("medium", "audio"): [80.2, 83.9, 72.1, 84.3, 76.8, 100.0, 79.5],
    ("long", "frames"): [73.4, 70.1, 58.3, 63.3, 65.1, 70.8, 67.4],
    ("long", "subs"): [83.0, 71.4, 77.5, 70.0, 74.6, 87.5, 77.4],
    ("long", "audio"): [81.1, 73.2, 72.6, 63.3, 66.7, 83.3, 73.6],
    ("all", "frames"): [74.1, 77.9, 68.6, 78.8, 77.4, 78.2, 75.0],
    ("all", "subs"): [83.2, 81.8, 77.7, 81.5, 80.3, 85.9, 81.3],
    ("all", "audio"): [80.9, 82.4, 74.6, 78.8, 78.0, 89.7, 79.4],
}
cnt = {(u, d): int(((df.duration == u) & (df.domain == d)).sum()) for u in DUR for d in DOM}
t5 = {"question_counts_in_parquet": {f"{u}|{d}": c for (u, d), c in cnt.items()}, "cells": {}, "weighted_overall": {}}
infeasible = []
for (u, mod), row in T5.items():
    for j, d in enumerate(DOM):
        nn = cnt[(u, d)] if u != "all" else sum(cnt[(x, d)] for x in DUR)
        ok = any(round(100 * k / nn, 1) == row[j] for k in range(nn + 1))
        if not ok:
            # 가능한 분모 중 가장 작은 n 탐색
            cand = [m for m in range(1, 200) if any(round(100 * k / m, 1) == row[j] for k in range(m + 1))]
            infeasible.append({"cell": f"{u}|{mod}|{d}", "value": row[j], "n_in_data": nn, "smallest_feasible_n": cand[0] if cand else None})
    if u != "all":
        w = sum(row[j] * cnt[(u, d)] for j, d in enumerate(DOM)) / sum(cnt[(u, d)] for d in DOM)
    else:
        w = sum(row[j] * sum(cnt[(x, d)] for x in DUR) for j, d in enumerate(DOM)) / n
    t5["weighted_overall"][f"{u}|{mod}"] = {"weighted_by_data_counts": round(w, 2), "reported": row[6], "diff": round(row[6] - w, 2)}
t5["cells_infeasible_with_data_counts"] = infeasible
# 다국어 칸: 논문 전체 열의 값이 n=78에서 정확히 나오는지
t5["multilingual_overall_n78"] = {mod: [round(100 * k / 78, 1) for k in range(79) if round(100 * k / 78, 1) == T5[("all", mod)][5]] for mod in ("frames", "subs", "audio")}
t5["multilingual_overall_n90"] = {mod: [round(100 * k / 90, 1) for k in range(91) if round(100 * k / 90, 1) == T5[("all", mod)][5]] for mod in ("frames", "subs", "audio")}
out["table5_checks"] = t5
# 표 5 Gemini 열 대 표 4 Gemini 행 (같은 값이어야 함)
out["table5_vs_table4_gemini"] = {
    "short_frames": [T5[("short", "frames")][6], T4["Gemini 1.5 Pro"][0]],
    "overall_frames": [T5[("all", "frames")][6], T4["Gemini 1.5 Pro"][6]],
    "mean_of_three_durations_frames": round((81.7 + 74.3 + 67.4) / 3, 2),
    "mean_of_three_durations_subs": round((84.5 + 81.0 + 77.4) / 3, 2),
}

# ------------------------------------------------------------ 5. 정답 위치
ans = df.answer.map("ABCD".index).values
cnts = np.bincount(ans, minlength=4)
chi_a = float(((cnts - n / 4) ** 2 / (n / 4)).sum())
pos = {"counts": cnts.tolist(), "pct": (100 * cnts / n).round(2).tolist(), "paper_pct": [25.1, 27.2, 25.3, 22.4],
       "chi2_df3": chi_a, "p": float(stats.chi2.sf(chi_a, 3)),
       "majority_letter_acc": float(cnts.max() / n), "majority_wilson95": wilson(int(cnts.max()), n),
       "by_duration": {}, "by_task_type_p": {}, "by_domain_p": {}}
for u in DUR:
    c = np.bincount(ans[(df.duration == u).values], minlength=4)
    e = c.sum() / 4
    ch = float(((c - e) ** 2 / e).sum())
    pos["by_duration"][u] = {"counts": c.tolist(), "chi2_df3": ch, "p": float(stats.chi2.sf(ch, 3))}
ct = pd.crosstab(df.duration, df.answer)
c2, p2, d2, _ = stats.chi2_contingency(ct.values)
pos["duration_x_position_independence"] = {"chi2": float(c2), "df": int(d2), "p": float(p2)}
pv = {}
for t, g in df.groupby("task_type"):
    c = np.bincount(g.answer.map("ABCD".index).values, minlength=4)
    e = c.sum() / 4
    pv[t] = float(stats.chi2.sf(((c - e) ** 2 / e).sum(), 3))
adj = holm(pv)
pos["by_task_type_p"] = {t: {"p": pv[t], "holm": adj[t]} for t in pv}
# 같은 영상 세 문항의 정답 글자 일치
g = df.groupby("video_id").answer.apply(list)
same3 = float(np.mean([len(set(x)) == 1 for x in g]))
exp3 = float(((cnts / n) ** 3).sum())
pos["same_letter_all_three_questions"] = {"observed": same3, "expected_independent": exp3}
# 연속 번호 질문 간 같은 글자 (q1=q2, q2=q3)
adj_same = float(np.mean([(x[0] == x[1]) + (x[1] == x[2]) for x in g]) / 2)
pos["adjacent_question_same_letter"] = {"observed": adj_same, "expected_independent": float(((cnts / n) ** 2).sum())}
dist = collections.Counter(len(set(x)) for x in g)
pos["distinct_letters_among_3_questions"] = {str(k): v for k, v in sorted(dist.items())}
pm = cnts / n
e3 = {3: 0.0, 2: 0.0, 1: float((pm ** 3).sum())}
e3[3] = float(6 * sum(pm[a] * pm[b] * pm[c] for a in range(4) for b in range(a + 1, 4) for c in range(b + 1, 4)))
e3[2] = 1 - e3[1] - e3[3]
pos["distinct_letters_expected_independent_(count)"] = {str(k): round(900 * v, 1) for k, v in sorted(e3.items())}
out["answer_position"] = pos

# ------------------------------------------------------------ 6. 보기 길이 편향
def tok(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


rows = []
for i, r in df.iterrows():
    opts = [strip_letter(x) for x in r.options]
    L = np.array([len(x) for x in opts], float)
    W = np.array([words(x) for x in opts], float)
    S = [tok(x) for x in opts]
    jac = np.array([np.mean([len(S[a] & S[b]) / max(1, len(S[a] | S[b])) for b in range(4) if b != a]) for a in range(4)])
    qt = tok(r.question)
    qov = np.array([len(S[a] & qt) / max(1, len(S[a])) for a in range(4)])
    rows.append(dict(y="ABCD".index(r.answer), L=L, W=W, jac=jac, qov=qov, vid=r.video_id, dur=r.duration))


def acc_of(sel, rs):
    tot = 0.0
    for r in rs:
        s = sel(r)
        best = s == s.max()
        tot += (1.0 / best.sum()) if best[r["y"]] else 0.0
    return tot / len(rs)


H = {"longest_by_chars": lambda r: r["L"], "shortest_by_chars": lambda r: -r["L"],
     "longest_by_words": lambda r: r["W"], "shortest_by_words": lambda r: -r["W"],
     "most_central_jaccard": lambda r: r["jac"], "least_central_jaccard": lambda r: -r["jac"],
     "most_question_overlap": lambda r: r["qov"], "always_B": lambda r: np.array([0, 1, 0, 0.0]),
     "always_A": lambda r: np.array([1, 0, 0, 0.0])}
res, pvals = {}, {}
for k, f in H.items():
    a = acc_of(f, rows)
    kk = round(a * n)
    pvals[k] = float(stats.binomtest(kk, n, 0.25).pvalue)
    res[k] = {"acc": a, "wilson95": wilson(kk, n), "p_vs_chance_0.25": pvals[k]}
adj = holm(pvals)
for k in res:
    res[k]["p_holm"] = adj[k]
rank = collections.Counter()
for r in rows:
    # 동점이면 해당 순위 구간에 1/k씩 나눠 넣는다 (1 = 가장 긺)
    hi = int((r["L"] > r["L"][r["y"]]).sum())
    k_ = int((r["L"] == r["L"][r["y"]]).sum())
    for q in range(hi, hi + k_):
        rank[q + 1] += 1.0 / k_
rk = [round(rank.get(i, 0), 2) for i in range(1, 5)]
out_ties = float(np.mean([len(set(r["L"])) < 4 for r in rows]))
rchi = float(sum((k - n / 4) ** 2 / (n / 4) for k in rk))
cl = np.array([r["L"][r["y"]] for r in rows])
dl = np.array([np.delete(r["L"], r["y"]).mean() for r in rows])
dd = cl - dl
out["option_surface"] = {
    "heuristics_all_2700": res,
    "correct_len_rank_counts_(1=longest)": rk,
    "share_questions_with_tied_char_lengths": out_ties,
    "rank_chi2_df3": rchi, "rank_chi2_p": float(stats.chi2.sf(rchi, 3)),
    "mean_chars_correct": float(cl.mean()), "mean_chars_distractor": float(dl.mean()),
    "paired_diff_chars": float(dd.mean()), "paired_t": float(dd.mean() / (dd.std(ddof=1) / math.sqrt(n))),
    "cohen_dz": float(dd.mean() / dd.std(ddof=1)),
}
# 길이 순위 규칙 r번째(0=가장 짧음)의 정확도와 영상 단위 교차 검증
def credit(row, r, key="L"):
    v = np.sort(row[key])[r]
    hit = row[key] == v
    return (1.0 / hit.sum()) if hit[row["y"]] else 0.0


def cv_rank(rs, key, K):
    vids = sorted({r["vid"] for r in rs})
    fold = {v: i % K for i, v in enumerate(vids)}
    tot, picked = 0.0, []
    for f in range(K):
        tr = [r for r in rs if fold[r["vid"]] != f]
        te = [r for r in rs if fold[r["vid"]] == f]
        br = max(range(4), key=lambda q: sum(credit(r, q, key) for r in tr))
        picked.append(br)
        tot += sum(credit(r, br, key) for r in te)
    return tot / len(rs), picked


lr = {}
for key, nm in (("L", "chars"), ("W", "words")):
    t = {f"rank{r}_(0=shortest)": sum(credit(x, r, key) for x in rows) / n for r in range(4)}
    for K in (2, 5):
        a, picked = cv_rank(rows, key, K)
        t[f"cv_{K}fold_by_video"] = {"heldout_acc": a, "wilson95": wilson(round(a * n), n), "picked_rank_per_fold": picked}
    lr[nm] = t
# 길이 구간별
bydur = {}
for u in DUR:
    rs = [r for r in rows if r["dur"] == u]
    a, picked = cv_rank(rs, "L", 5)
    bydur[u] = {"n": len(rs), "rank_acc_chars_(0=shortest)": [sum(credit(x, r) for x in rs) / len(rs) for r in range(4)],
                "cv_5fold_acc": a, "wilson95": wilson(round(a * len(rs)), len(rs)), "picked": picked,
                "longest_acc": acc_of(H["longest_by_chars"], rs)}
lr["by_duration_chars"] = bydur
out["length_rank_rule"] = lr
# 문항 수준에서 가장 긴 보기를 고르는 규칙과 위치 규칙을 합친 2특징 조건부 로짓(최대우도, 수치 최적화 없이 격자)
# 특징: 길이 순위 (4칸 원핫), 위치 (4칸 원핫). 영상 단위 5겹 교차검증, 홀드아웃 정확도
def feats(r):
    rk_ = np.argsort(np.argsort(r["L"], kind="stable"), kind="stable")  # 0=짧음
    F = np.zeros((4, 8))
    for a in range(4):
        F[a, rk_[a]] = 1
        F[a, 4 + a] = 1
    return F


def fit(rs, l2=1.0, iters=300, lr_=0.5):
    w = np.zeros(8)
    Fs = [feats(r) for r in rs]
    ys = [r["y"] for r in rs]
    for _ in range(iters):
        g = np.zeros(8)
        for F, y in zip(Fs, ys):
            s = F @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            g += F[y] - p @ F
        w += lr_ * (g / len(rs) - l2 * w / len(rs))
    return w


vids = sorted({r["vid"] for r in rows})
fold = {v: i % 5 for i, v in enumerate(vids)}
hit = 0.0
for f in range(5):
    tr = [r for r in rows if fold[r["vid"]] != f]
    te = [r for r in rows if fold[r["vid"]] == f]
    w = fit(tr)
    for r in te:
        s = feats(r) @ w
        hit += 1.0 if int(np.argmax(s)) == r["y"] else 0.0
out["conditional_logit_len_rank_plus_position_cv5"] = {"heldout_acc": hit / n, "wilson95": wilson(round(hit), n)}

# ------------------------------------------------------------ 7. 구분 가능성
def mde_unpaired(nn, p=0.5, deff=1.0):
    return (z975 + zb80) * math.sqrt(deff * 2 * p * (1 - p) / nn)


def mde_paired(nn, disc, deff=1.0):
    lo, hi = 1e-6, disc
    for _ in range(100):
        mid = (lo + hi) / 2
        need = deff * (z975 * math.sqrt(disc) + zb80 * math.sqrt(max(disc - mid * mid, 0))) ** 2 / (mid * mid)
        if need > nn:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


mde = {}
for nn, lab in ((900, "one_duration"), (2700, "all")):
    mde[lab] = {
        "wilson_half_width_p0.5_pp": 100 * (wilson(nn // 2, nn)[1] - wilson(nn // 2, nn)[0]) / 2,
        "mde_unpaired_pp": 100 * mde_unpaired(nn),
        "mde_unpaired_deff1.4_pp": 100 * mde_unpaired(nn, deff=1.4),
        "mde_paired_disc0.2_pp": 100 * mde_paired(nn, 0.2),
        "mde_paired_disc0.3_pp": 100 * mde_paired(nn, 0.3),
        "mde_paired_disc0.3_deff1.4_pp": 100 * mde_paired(nn, 0.3, 1.4),
    }
out["mde"] = mde
# 클러스터링: 영상당 3문항, 영상 수 300/900. 설계효과 1+(3-1)rho, rho=0.1,0.2,0.3
out["design_effect_m3"] = {str(r_): 1 + 2 * r_ for r_ in (0.1, 0.2, 0.3)}


def z_unpaired(a, b, nn):
    pa, pb = a / 100, b / 100
    return abs(pa - pb) / math.sqrt(pa * (1 - pa) / nn + pb * (1 - pb) / nn)


def z_paired_bound(a, b, nn, disc):
    return abs(a - b) / 100 / math.sqrt(disc / nn)


# 표 4 w/o subs 전체 점수: 인접 모델 차이
srt = sorted(T4.items(), key=lambda kv: -kv[1][6])
adjc = []
for (m1, v1), (m2, v2) in zip(srt[:-1], srt[1:]):
    d_ = v1[6] - v2[6]
    adjc.append({"hi": m1, "lo": m2, "diff": round(d_, 1), "z_unpaired_n2700": z_unpaired(v1[6], v2[6], 2700),
                 "z_paired_disc0.3": z_paired_bound(v1[6], v2[6], 2700, 0.3),
                 "z_paired_disc0.3_deff1.4": z_paired_bound(v1[6], v2[6], 2700, 0.3) / math.sqrt(1.4)})
out["table4_adjacent_pairs_wo_subs"] = adjc
# 전 쌍(120쌍) 구분 가능 개수
pairs = {"unpaired": 0, "paired_disc0.3": 0, "paired_disc0.3_deff1.4": 0, "paired_disc0.15": 0, "total": 0}
names = list(T4)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = T4[names[i]][6], T4[names[j]][6]
        pairs["total"] += 1
        pairs["unpaired"] += z_unpaired(a, b, 2700) > z975
        pairs["paired_disc0.3"] += z_paired_bound(a, b, 2700, 0.3) > z975
        pairs["paired_disc0.3_deff1.4"] += z_paired_bound(a, b, 2700, 0.3) / math.sqrt(1.4) > z975
        pairs["paired_disc0.15"] += z_paired_bound(a, b, 2700, 0.15) > z975
out["table4_all_pairs_distinguishable"] = {k: int(v) for k, v in pairs.items()}
# 구간 단위 (n=900) 비교
adjd = {}
for di, u in enumerate(DUR):
    s2 = sorted(T4.items(), key=lambda kv: -kv[1][2 * di])
    c1 = c2 = 0
    for (m1, v1), (m2, v2) in zip(s2[:-1], s2[1:]):
        c1 += z_unpaired(v1[2 * di], v2[2 * di], 900) > z975
        c2 += z_paired_bound(v1[2 * di], v2[2 * di], 900, 0.3) > z975
    adjd[u] = {"adjacent_pairs": len(s2) - 1, "unpaired_distinguishable": int(c1), "paired_disc0.3_distinguishable": int(c2)}
out["table4_adjacent_pairs_by_duration_wo_subs"] = adjd
# 순위 뒤바뀜 점검: 구간별 순위가 전체 순위와 다른 모델 수
def ranks(vals):
    return stats.rankdata([-v for v in vals], method="min")


rk_all = ranks([v[6] for v in T4.values()])
out["rank_changes_by_duration_wo_subs"] = {
    u: {"spearman_vs_overall": float(stats.spearmanr(rk_all, ranks([v[2 * di] for v in T4.values()])).statistic),
        "n_models_changing_rank": int((rk_all != ranks([v[2 * di] for v in T4.values()])).sum())}
    for di, u in enumerate(DUR)}
# 길이별 하락: 짧음-긴 (w/o subs), 서로 다른 문항 900개씩 → 비짝지음
dec = {}
for m, v in T4.items():
    drop = v[0] - v[4]
    dec[m] = {"drop_pp": round(drop, 1), "z_unpaired_n900": z_unpaired(v[0], v[4], 900),
              "z_unpaired_deff1.4": z_unpaired(v[0], v[4], 900) / math.sqrt(1.4),
              "ratio_long_over_short": round(v[4] / v[0], 3)}
out["duration_decline_wo_subs"] = dec
out["duration_decline_summary"] = {
    "min_drop": min(d["drop_pp"] for d in dec.values()), "max_drop": max(d["drop_pp"] for d in dec.values()),
    "all_z_gt_1.96_unpaired": all(d["z_unpaired_n900"] > z975 for d in dec.values()),
    "n_models_z_gt_1.96_after_deff1.4": sum(d["z_unpaired_deff1.4"] > z975 for d in dec.values()),
    "short_to_medium_drop_mean": float(np.mean([v[0] - v[2] for v in T4.values()])),
    "medium_to_long_drop_mean": float(np.mean([v[2] - v[4] for v in T4.values()])),
}
# 자막 이득 (같은 문항: 짝지음). 이득 = w/ - w/o, 전체
gain = {}
for m, v in T4.items():
    g_ = v[7] - v[6]
    gain[m] = {"gain_pp": round(g_, 1), "z_paired_disc0.15": z_paired_bound(v[7], v[6], 2700, 0.15) * (1 if g_ >= 0 else -1),
               "z_paired_disc0.25": z_paired_bound(v[7], v[6], 2700, 0.25) * (1 if g_ >= 0 else -1)}
out["subtitle_gain_overall"] = gain
out["subtitle_gain_summary"] = {
    "n_models": len(gain), "n_negative_or_zero": sum(g["gain_pp"] <= 0 for g in gain.values()),
    "n_not_significant_disc0.25": sum(abs(g["z_paired_disc0.25"]) < z975 for g in gain.values()),
    "gain_by_duration_mean": {u: float(np.mean([v[2 * di + 1] - v[2 * di] for v in T4.values()])) for di, u in enumerate(DUR)},
}
# Gemini 자막 조건 비대칭: 논문은 Gemini만 전체 자막, 나머지는 샘플 프레임에 맞춘 자막 (v2 본문)
# 정성 사실이라 계산 없음.
# 텍스트만 필터: 논문 "Gemini 1.5 Pro 텍스트만 정확도 < 15%" 대 무작위 25%
out["text_only_filter"] = {
    "chance": 0.25, "paper_claim_upper_bound": 0.15,
    "z_15pct_vs_chance_n2700": (0.15 - 0.25) / math.sqrt(0.25 * 0.75 / 2700),
    "wilson_half_width_at_15pct_n2700_pp": 100 * (wilson(405, 2700)[1] - wilson(405, 2700)[0]) / 2,
}


# ------------------------------------------------------------ 7b. v1(2024-05-31) 대 v3(2025-05-30) 표 4: 같은 모델의 전체 점수 변화 (v1 값은 arXiv v1 PDF 전사)
V1 = {  # 모델: (w/o, w/)   GPT-4o는 프레임 수가 10에서 384로 바뀌어 따로 본다
    "Qwen-VL-Chat": (40.9, 41.7), "Qwen-VL-Max": (51.8, 51.7), "InternVL-Chat-V1.5": (51.5, 53.2), "Video-LLaVA": (40.4, 42.3),
    "ST-LLM": (38.6, 43.2), "Chat-UniVi-V1.5": (41.2, 46.3), "LLaVA-NeXT-Video": (52.5, 56.0), "GPT-4V": (60.7, 63.7), "Gemini 1.5 Pro": (75.7, 81.6),
}
dv = {m: (round(T4[m][6] - v[0], 1), round(T4[m][7] - v[1], 1)) for m, v in V1.items()}
allv = [x for t in dv.values() for x in t]
out["v1_to_v3_table4_drift"] = {
    "per_model_diff_(wo,w)": dv, "mean_diff": float(np.mean(allv)), "min": min(allv), "max": max(allv),
    "n_negative": int(sum(x < 0 for x in allv)), "n_cells": len(allv),
    "gpt4o_v1_to_v3": {"frames_10_to_384": True, "wo": (66.2, 71.9), "w": (65.8, 77.2),
                       "z_unpaired_n2700_wo": z_unpaired(66.2, 71.9, 2700), "z_unpaired_n2700_w": z_unpaired(65.8, 77.2, 2700)},
    "frames_per_model_v3_supplement": {"GPT-4V": 10, "GPT-4o": 384, "Video-LLaVA": 8, "VideoChat2-Mistral": 16, "ST-LLM": 64,
                                       "Chat-UniVi-V1.5": 64, "LLaVA-NeXT-Video": 32, "VILA-1.5": 8, "Qwen-VL-Chat/Max": 4, "InternVL-Chat-V1.5": 10},
}

# ------------------------------------------------------------ 8. 리더보드 스냅샷 (video-mme.github.io, 2026-12-28 WebFetch 전사)
LB_TXT = """video-SALMONN 2+|72B|2025-09-28|79.7|81.6|85.0|85.4|81.7|83.0|72.3|76.4
Gemini 1.5 Pro|-|2024-06-15|75.0|81.3|81.7|84.5|74.3|81.0|67.4|77.4
JT4.1|-|2026-11-19|71.2|79.9|82.3|85.1|69.7|78.3|61.7|76.3
AdaReTaKe|72B|2025-03-04|73.5|79.6|80.6|82.8|74.9|79.7|65.0|76.4
JT-VL-Chat|38B|2025-07-24|70.6|79.1|81.6|84.3|68.6|76.9|61.6|76.1
Qwen2-VL|72B|2024-08-19|71.2|77.8|80.1|82.2|71.3|76.8|62.2|74.3
GPT-4o|-|2024-06-15|71.9|77.2|80.0|82.8|70.3|76.6|65.3|72.1
LLaVA-Video|72B|2024-08-28|70.6|76.9|81.4|82.8|68.9|75.6|61.5|72.5
Gemini 1.5 Flash|-|2024-06-15|70.3|75.0|78.8|79.8|68.8|74.7|61.1|68.8
Oryx-1.5|34B|2024-10-21|67.3|74.9|77.3|80.6|65.3|74.3|59.3|69.9
InternVL2.5|72B|2024-12-13|72.1|74.0|82.8|83.2|70.9|74.1|62.6|64.8
Keye-VL-1.5|8B|2025-08-29|73.0|74.0|81.2|84.0|70.7|71.9|67.1|66.2
TSPO|72B|2025-09-22|73.0|73.7|81.3|83.4|73.6|74.2|64.0|63.6
ViLAMP|7B|2025-04-02|67.5|73.5|78.9|81.2|65.8|71.2|57.8|68.1
Aria|8x3.5B|2024-10-11|67.6|72.1|76.9|78.3|67.0|71.7|58.8|66.3
Long-VITA|14B|2025-07-23|67.0|72.0|75.0|77.0|66.0|73.0|59.0|66.0
LinVT|7B|2025-02-05|70.3|71.7|79.0|80.1|71.6|68.7|63.2|63.3
TPO|7B|2025-01-26|65.6|71.5|76.8|78.7|64.6|69.4|55.4|66.4
VideoLLaMA 3|7B|2025-01-24|66.2|70.3|80.1|80.2|63.7|69.6|54.9|61.0
LiveCC|7B|2025-04-26|64.1|70.3|74.8|76.6|63.9|70.3|53.7|64.1
QuoTA|7B|2025-03-04|65.9|70.0|77.1|79.0|64.9|68.0|55.7|62.9
NVILA|7B|2024-11-06|64.2|70.0|75.7|77.6|62.2|69.0|54.8|63.3
VideoChat-Flash|7B|2025-02-06|65.3|69.7|78.0|76.6|67.8|63.8|55.6|63.3
LLaVA-OneVision|72B|2024-08-08|66.3|69.6|76.7|79.3|62.2|66.9|60.0|62.4
GPT-4o mini|-|2024-07-21|64.8|68.9|72.5|74.9|63.1|68.3|58.6|63.4
ReTaKe|7B|2025-02-05|63.9|68.9|72.8|74.3|62.9|69.3|56.0|62.9
ByteVideoLLM|14B|2024-10-21|64.6|68.8|74.4|77.1|62.9|69.1|56.4|60.2
mPLUG-Owl3|7B|2024-11-13|59.3|68.1|70.0|72.8|57.7|66.9|50.1|64.5
MiniCPM-o 2.6|8B|2025-01-16|63.9|67.9|75.4|78.3|63.9|69.1|52.2|56.3
VideoLLaMA 2|72B|2024-08-29|62.4|64.7|69.8|72.0|59.9|63.0|57.6|59.0
MiniCPM-V 2.6|8B|2024-08-12|60.9|63.7|71.3|73.5|59.4|61.1|51.8|56.3
GPT-4V|-|2024-06-15|59.9|63.3|70.5|73.2|55.8|59.7|53.5|56.9
Claude 3.5 Sonnet|-|2024-07-30|60.0|62.9|71.0|73.5|57.4|60.1|51.2|54.7
TimeMarker|8B|2024-11-07|57.3|62.8|71.0|75.8|54.4|60.7|46.4|51.9
InternVL2|34B|2024-07-18|61.2|62.4|72.0|72.8|59.1|61.3|52.6|53.0
Video-XL|7B|2024-10-24|55.5|61.0|64.0|67.4|53.2|60.7|49.2|54.9
VITA|8x7B|2024-09-08|55.8|59.2|65.9|70.4|52.9|56.2|48.6|50.9
VITA 1.5|7B|2025-01-22|56.1|58.7|67.0|69.9|54.2|55.7|47.1|50.4
Kangaroo|8B|2024-07-23|56.0|57.6|66.1|68.0|55.3|55.4|46.6|49.3
Video-CCAM|14B|2024-07-16|53.2|57.4|62.2|66.0|50.6|56.3|46.7|49.9
Long-LLaVA|7B|2024-09-09|52.9|57.1|61.9|66.2|51.4|54.7|45.4|50.3
LongVA|7B|2024-06-25|52.6|54.3|61.1|61.6|50.4|53.6|46.2|47.6
InternVL-Chat-V1.5|20B|2024-06-15|50.7|52.4|60.2|61.7|46.4|49.1|45.6|46.6
Qwen-VL-Max|-|2024-06-15|51.3|51.2|55.8|57.6|49.2|48.9|48.9|47.0
ShareGemini|7B|2024-06-20|43.2|47.9|49.1|52.8|41.3|47.3|39.1|43.4
SliME|8B|2024-07-16|45.3|47.2|53.3|55.4|42.7|44.4|39.8|41.7
Chat-UniVi-v1.5|7B|2024-06-15|40.6|45.9|45.7|51.2|40.3|44.6|35.8|41.8
VideoChat2-Mistral|7B|2024-06-15|39.5|43.8|48.3|52.8|37.0|39.4|33.2|39.2
ShareGPT4Video|8B|2024-06-17|39.9|43.6|48.3|53.6|36.3|39.3|35.0|37.9
ST-LLM|7B|2024-06-15|37.9|42.3|45.7|48.4|36.8|41.4|31.3|36.9
Qwen-VL-Chat|7B|2024-06-15|41.1|41.9|46.9|47.3|38.7|40.4|37.8|37.9
Video-LLaVA|7B|2024-06-15|39.9|41.6|45.3|46.1|38.0|40.7|36.2|38.1"""
LB = []
for line in LB_TXT.splitlines():
    f = line.split("|")
    LB.append({"model": f[0], "params": f[1], "date": f[2], "overall_wo": float(f[3]), "overall_w": float(f[4]),
               "s_wo": float(f[5]), "s_w": float(f[6]), "m_wo": float(f[7]), "m_w": float(f[8]), "l_wo": float(f[9]), "l_w": float(f[10])})
(HERE / "leaderboard_snapshot_2026-12-28.json").write_text(json.dumps(LB, ensure_ascii=False, indent=0))
# 표 4 값과 일치(2024-06-15 등록 15행) 확인
t4_in_lb = 0
t4_mismatch = []
for r in LB:
    for m, v in T4.items():
        if m.lower().replace("-", "").replace(" ", "") == r["model"].lower().replace("-", "").replace(" ", "") or (m == "VITA-1.0" and r["model"] == "VITA") or (m == "VITA-1.5" and r["model"] == "VITA 1.5"):
            t4_in_lb += 1
            got = (r["s_wo"], r["s_w"], r["m_wo"], r["m_w"], r["l_wo"], r["l_w"], r["overall_wo"], r["overall_w"])
            if got != v:
                t4_mismatch.append(m)
# 행 산술: Overall = 세 구간 평균
ar = []
for r in LB:
    dwo = r["overall_wo"] - (r["s_wo"] + r["m_wo"] + r["l_wo"]) / 3
    dw = r["overall_w"] - (r["s_w"] + r["m_w"] + r["l_w"]) / 3
    if abs(dwo) > 0.15 or abs(dw) > 0.15:
        ar.append({"model": r["model"], "diff_wo": round(dwo, 2), "diff_w": round(dw, 2)})
dates = np.array([(pd.Timestamp(r["date"]) - pd.Timestamp("2024-06-15")).days for r in LB], float)
gain_lb = np.array([r["overall_w"] - r["overall_wo"] for r in LB])
drop_lb = np.array([r["s_wo"] - r["l_wo"] for r in LB])
ov = np.array([r["overall_wo"] for r in LB])
topw = sorted(LB, key=lambda r: -r["overall_wo"])[:8]
top1 = max(r["overall_wo"] for r in LB)
mde_all = 100 * mde_unpaired(2700)
out["leaderboard_snapshot"] = {
    "n_models": len(LB), "table4_rows_found": t4_in_lb, "table4_rows_value_mismatch": t4_mismatch,
    "rows_overall_not_mean_of_durations": ar,
    "top8_wo_subs": [(r["model"], r["date"], r["overall_wo"]) for r in topw],
    "top_wo": top1, "top_w": max(r["overall_w"] for r in LB),
    "n_within_unpaired_mde_of_top_wo": int(sum(top1 - r["overall_wo"] < mde_all for r in LB)),
    "unpaired_mde_all_pp": mde_all,
    "n_after_2024_12_31": int(sum(r["date"] > "2024-12-31" for r in LB)),
    "spearman_date_vs_overall_wo": float(stats.spearmanr(dates, ov).statistic),
    "spearman_date_vs_sub_gain": float(stats.spearmanr(dates, gain_lb).statistic),
    "spearman_date_vs_short_minus_long_drop": float(stats.spearmanr(dates, drop_lb).statistic),
    "spearman_overall_wo_vs_sub_gain": float(stats.spearmanr(ov, gain_lb).statistic),
    "spearman_overall_wo_vs_drop": float(stats.spearmanr(ov, drop_lb).statistic),
    "mean_sub_gain_models_wo_gt_70": float(gain_lb[ov > 70].mean()), "n_wo_gt_70": int((ov > 70).sum()),
    "mean_sub_gain_models_wo_lt_60": float(gain_lb[ov < 60].mean()), "n_wo_lt_60": int((ov < 60).sum()),
    "n_models_sub_hurts_overall": int((gain_lb < 0).sum()),
    "models_with_long_w_below_long_wo": [r["model"] for r in LB if r["l_w"] < r["l_wo"]],
    "models_with_overall_w_below_wo_and_gain_le_1": [(r["model"], round(r["overall_w"] - r["overall_wo"], 1)) for r in LB if r["overall_w"] - r["overall_wo"] <= 1.0],
}

col_best = {}
for k in ("s_wo", "s_w", "m_wo", "m_w", "l_wo", "l_w", "overall_wo", "overall_w"):
    b = max(LB, key=lambda r: r[k])
    col_best[k] = {"best": b[k], "model": b["model"], "date": b["date"],
                   "gemini15pro": next(r[k] for r in LB if r["model"] == "Gemini 1.5 Pro"),
                   "mde_pp_used": 100 * mde_unpaired(2700 if k.startswith("overall") else 900),
                   "n_rows_within_unpaired_mde_of_best_incl_self": int(sum(b[k] - r[k] < 100 * mde_unpaired(2700 if k.startswith("overall") else 900) for r in LB))}
out["leaderboard_column_best"] = col_best
# 열 뒤바뀜 의심: 자막 없음 점수가 있음보다 높은 구간 수가 2 이상인 행
sw = []
for r in LB:
    c = sum(r[a] > r[b] for a, b in (("s_wo", "s_w"), ("m_wo", "m_w"), ("l_wo", "l_w")))
    if c >= 2:
        sw.append((r["model"], c))
out["leaderboard_rows_wo_gt_w_in_2plus_durations"] = sw
# 이후 점수(이 저장소 다른 분석에서 확인한 값, w/o subs)
LATER = {"GPT-4o (논문 v3)": 71.9, "Gemini 1.5 Pro (논문 v3)": 75.0, "Qwen2-VL-72B": 71.2, "Qwen2.5-VL-72B": 73.3,
         "Qwen3-VL-32B Instruct": 76.6, "Qwen3-VL-235B Instruct": 79.2, "GPT-5 minimal (Qwen3-VL 표)": 77.3,
         "Gemini 2.5 Pro (Google 블로그, README 인용)": 84.8}
out["later_scores_wo_subs"] = {
    "scores": LATER,
    "z_qwen3vl235_vs_gpt5min_unpaired_n2700": z_unpaired(79.2, 77.3, 2700),
    "z_qwen25vl72_vs_qwen2vl72_unpaired_n2700": z_unpaired(73.3, 71.2, 2700),
    "gemini25pro_gain_over_gemini15pro": 84.8 - 75.0,
    "headroom_below_100_for_84.8": 100 - 84.8,
    "wilson95_84.8_n2700": [100 * v for v in wilson(round(0.848 * 2700), 2700)],
}
(HERE / "video_mme_check_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print("ok", len(json.dumps(out, default=float)))
