"""EgoSchema 공개 메타데이터 재계산 (질문 원문은 출력하지 않고 집계만 낸다).
입력: data/questions.json (5031문항), data/subset_answers.json (정답 공개 500문항), data/uid_to_ego4d.json
      (공식 저장소 egoschema/EgoSchema 커밋 505c787, data/는 gitignore라 아래 README의 curl로 받는다)
출력: analysis/egoschema_check_results.json
실행: OMP_NUM_THREADS=1 python3 analysis/egoschema_check.py   (numpy, scipy, 표준 라이브러리. 모델 호출 없음)
"""
import collections
import json
import math
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
out = {}

Q = json.load(open(os.path.join(D, "questions.json")))
A = json.load(open(os.path.join(D, "subset_answers.json")))
U = json.load(open(os.path.join(D, "uid_to_ego4d.json")))
OPT = [f"option {i}" for i in range(5)]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


# ------------------------------------------------------------ 1. 구조: 문항, 클립, 시간
n = len(Q)
dur = collections.Counter(v["ending_sec"] - v["starting_sec"] for v in U.values())
clips = collections.Counter((v["video_uid"], v["starting_sec"], v["ending_sec"]) for v in U.values())
srcs = collections.Counter(v["video_uid"] for v in U.values())
per_clip = collections.Counter(clips.values())
# 같은 원본 영상 안의 서로 다른 클립이 시간상 겹치는지
by_src = collections.defaultdict(set)
for (s, a, b) in clips:
    by_src[s].add((a, b))
overlap_pairs = 0
for s, iv in by_src.items():
    iv = sorted(iv)
    for i in range(len(iv) - 1):
        if iv[i + 1][0] < iv[i][1]:
            overlap_pairs += 1
sub_uids = set(A)
sub_clips = {(U[x]["video_uid"], U[x]["starting_sec"], U[x]["ending_sec"]) for x in sub_uids}
hidden_same_clip = sum(
    1 for x in Q if x["q_uid"] not in sub_uids and (U[x["q_uid"]]["video_uid"], U[x["q_uid"]]["starting_sec"], U[x["q_uid"]]["ending_sec"]) in sub_clips
)
sub_src = {U[x]["video_uid"] for x in sub_uids}
hidden_same_src = sum(1 for x in Q if x["q_uid"] not in sub_uids and U[x["q_uid"]]["video_uid"] in sub_src)
mbar = sum(k * k * c for k, c in per_clip.items()) / sum(k * c for k, c in per_clip.items())
out["structure"] = {
    "n_questions": n,
    "paper_datasheet_n": 5063,
    "diff_vs_datasheet": 5063 - n,
    "clip_durations_sec": dict(dur),
    "hours_if_every_question_counted": n * 180 / 3600,
    "n_unique_clips": len(clips),
    "hours_unique_clips": len(clips) * 180 / 3600,
    "n_source_videos": len(srcs),
    "questions_per_clip": {str(k): v for k, v in sorted(per_clip.items())},
    "max_clips_per_source_video": max(collections.Counter(s for (s, _, _) in clips).values()),
    "overlapping_adjacent_clip_pairs_in_same_source": overlap_pairs,
    "subset_n": len(A),
    "subset_unique_clips": len(sub_clips),
    "subset_source_videos": len(sub_src),
    "hidden_questions_sharing_a_clip_with_subset": hidden_same_clip,
    "hidden_questions_sharing_a_source_video_with_subset": hidden_same_src,
    "n_hidden": n - len(A),
    "mean_cluster_size_weighted": mbar,
    "design_effect_formula": "1 + (mbar - 1) * rho; mbar = sum m^2 / sum m",
}

# ------------------------------------------------------------ 2. 클립당 생성 3문항, 생존 이항 모형
m = n / len(clips)  # 생존 클립당 평균 문항
# E[k | k>=1] = 3p / (1-(1-p)^3) = m, p를 이분법으로
lo, hi = 1e-6, 0.999
for _ in range(200):
    mid = (lo + hi) / 2
    f = 3 * mid / (1 - (1 - mid) ** 3)
    if f < m:
        lo = mid
    else:
        hi = mid
p = (lo + hi) / 2
den = 1 - (1 - p) ** 3
pred = {1: 3 * p * (1 - p) ** 2 / den, 2: 3 * p * p * (1 - p) / den, 3: p ** 3 / den}
obs = {k: per_clip[k] / len(clips) for k in (1, 2, 3)}
exp_counts = {k: pred[k] * len(clips) for k in (1, 2, 3)}
chi = sum((per_clip[k] - exp_counts[k]) ** 2 / exp_counts[k] for k in (1, 2, 3))
out["survival_binomial"] = {
    "assumption": "클립당 3문항을 독립 확률 p로 최종 채택, 채택 0건인 클립은 관측되지 않음(절단 이항)",
    "fitted_p_per_generated_question": p,
    "implied_generated_clips": len(clips) / den,
    "implied_generated_questions": 3 * len(clips) / den,
    "implied_overall_keep_rate": n / (3 * len(clips) / den),
    "pred_share": pred,
    "obs_share": obs,
    "chi2_df1_(3 cells, 1 fitted p)": chi,
    "chi2_p": float(stats.chi2.sf(chi, 1)),
    "paper_first_round_keep_rate_range": [0.20, 0.25],
    "note": "논문은 1차에서 4-5배 줄이고(남는 비율 20-25%) 2차 통과 97% 이상이라고 적었다. 채택률 p는 그 범위와 비교한다.",
}

# ------------------------------------------------------------ 3. 정답 분포 (500문항)
cnt = collections.Counter(A.values())
ks = [cnt.get(i, 0) for i in range(5)]
chi2 = sum((k - 100) ** 2 / 100 for k in ks)
out["answer_position"] = {
    "counts": ks,
    "shares": [k / 500 for k in ks],
    "wilson95": [wilson(k, 500) for k in ks],
    "chi2_df4": chi2,
    "chi2_p": float(math.exp(-chi2 / 2) * (1 + chi2 / 2)),  # df=4 닫힌 식
    "max_class_acc": max(ks) / 500,
    "max_class_wilson95": wilson(max(ks), 500),
    "max_class_vs_chance_binom_p_two_sided": float(stats.binomtest(max(ks), 500, 0.2).pvalue),
    "note": "사후에 가장 큰 칸(보기 4)을 고른 것이라 단일 비교의 p값은 낙관적이다. 5칸 중 최대를 고르는 보정은 아래 bonferroni 참조",
}
out["answer_position"]["max_class_p_bonferroni5"] = min(1.0, 5 * out["answer_position"]["max_class_vs_chance_binom_p_two_sided"])

# ------------------------------------------------------------ 4. 보기 표면 특징 기준선 (정답 공개 500문항, 모델 호출 없음)
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
sub = [x for x in Q if x["q_uid"] in A]
rows = []
for x in sub:
    opts = [x[o] for o in OPT]
    T = [tok(o) for o in opts]
    qt = set(tok(x["question"]))
    L = np.array([len(o) for o in opts], float)
    W = np.array([len(t) for t in T], float)
    S = [set(t) for t in T]
    jac = np.zeros(5)
    for i in range(5):
        jac[i] = np.mean([len(S[i] & S[j]) / max(1, len(S[i] | S[j])) for j in range(5) if j != i])
    qov = np.array([len(S[i] & qt) / max(1, len(S[i])) for i in range(5)])
    rows.append((A[x["q_uid"]], L, W, jac, qov))


def heuristic_acc(sel):
    """sel(row)->점수 5개, 최고점 선택, 동점은 1/k 기대 점수"""
    tot = 0.0
    for (y, L, W, jac, qov) in rows:
        s = sel(L, W, jac, qov)
        best = s == s.max()
        tot += (1.0 / best.sum()) if best[y] else 0.0
    return tot


H = {
    "longest_by_chars": lambda L, W, j, q: L,
    "shortest_by_chars": lambda L, W, j, q: -L,
    "longest_by_words": lambda L, W, j, q: W,
    "most_central_jaccard": lambda L, W, j, q: j,
    "least_central_jaccard": lambda L, W, j, q: -j,
    "most_question_overlap": lambda L, W, j, q: q,
}
res = {}
pv = {}
for k, f in H.items():
    c = heuristic_acc(f)
    lo_, hi_ = wilson(round(c), 500)
    pv[k] = float(stats.binomtest(int(round(c)), 500, 0.2).pvalue)
    res[k] = {"acc": c / 500, "wilson95": [lo_, hi_], "p_vs_chance": pv[k]}
# Holm
order = sorted(pv, key=pv.get)
adj = {}
mx = 0.0
for i, k in enumerate(order):
    v = min(1.0, (len(order) - i) * pv[k])
    mx = max(mx, v)
    adj[k] = mx
for k in res:
    res[k]["p_holm_6"] = adj[k]
# 정답 보기의 길이 순위 분포
rank = collections.Counter()
for (y, L, W, jac, qov) in rows:
    r = 1 + int((L > L[y]).sum())  # 1 = 가장 긺
    rank[r] += 1
rk = [rank.get(i, 0) for i in range(1, 6)]
rchi = sum((k - 100) ** 2 / 100 for k in rk)
cl = np.array([r[1][r[0]] for r in rows])
dl = np.array([np.delete(r[1], r[0]).mean() for r in rows])
cw = np.array([r[2][r[0]] for r in rows])
dw = np.array([np.delete(r[2], r[0]).mean() for r in rows])
d = cl - dl
out["option_surface_baselines"] = {
    "n": 500,
    "heuristics": res,
    "correct_len_rank_counts_(1=longest)": rk,
    "rank_chi2_df4": rchi,
    "rank_chi2_p": float(math.exp(-rchi / 2) * (1 + rchi / 2)),
    "mean_chars_correct": float(cl.mean()),
    "mean_chars_distractor": float(dl.mean()),
    "mean_words_correct": float(cw.mean()),
    "mean_words_distractor": float(dw.mean()),
    "paired_t_chars_diff": float(d.mean()),
    "paired_t_chars_se": float(d.std(ddof=1) / math.sqrt(500)),
    "paired_t_chars_t": float(d.mean() / (d.std(ddof=1) / math.sqrt(500))),
    "cohen_dz_chars": float(d.mean() / d.std(ddof=1)),
}


# ------------------------------------------------------------ 4b. 길이 순위 규칙: 사후 선택 보정(영상 단위 2겹 교차 검증)
def rank_rule_credit(y, L, r):
    """오름차순 길이의 r번째(0=가장 짧음) 값을 가진 보기를 고른다. 동점이면 1/k 기대 점수."""
    v = np.sort(L)[r]
    hit = L == v
    return (1.0 / hit.sum()) if hit[y] else 0.0


Lrows = [(A[x["q_uid"]], np.array([len(x[o]) for o in OPT], float), U[x["q_uid"]]["video_uid"]) for x in sub]
Wrows = [(A[x["q_uid"]], np.array([len(tok(x[o])) for o in OPT], float), U[x["q_uid"]]["video_uid"]) for x in sub]
vids_sorted = sorted({r[2] for r in Lrows})
fold = {v: i % 2 for i, v in enumerate(vids_sorted)}


def cv_rank(rows):
    accs = {}
    for f in (0, 1):
        tr = [r for r in rows if fold[r[2]] != f]
        te = [r for r in rows if fold[r[2]] == f]
        best_r = max(range(5), key=lambda r: sum(rank_rule_credit(y, L, r) for y, L, _ in tr))
        accs[f] = (best_r, sum(rank_rule_credit(y, L, best_r) for y, L, _ in te), len(te),
                   [sum(rank_rule_credit(y, L, r) for y, L, _ in tr) / len(tr) for r in range(5)])
    tot = sum(a[1] for a in accs.values()) / sum(a[2] for a in accs.values())
    return accs, tot


rank_tab = {}
for name, rows_ in (("chars", Lrows), ("words", Wrows)):
    rank_tab[name] = {f"rank{r}_(0=shortest)": sum(rank_rule_credit(y, L, r) for y, L, _ in rows_) / 500 for r in range(5)}
    accs, tot = cv_rank(rows_)
    rank_tab[name]["cv_2fold_by_source_video"] = {
        "selected_rank_per_fold": [accs[0][0], accs[1][0]],
        "heldout_acc": tot,
        "heldout_wilson95": wilson(round(tot * 500), 500),
        "fold_sizes": [accs[0][2], accs[1][2]],
        "heldout_acc_by_fold": [accs[0][1] / accs[0][2], accs[1][1] / accs[1][2]],
    }
    k = round(rank_tab[name]["rank1_(0=shortest)"] * 500)
    rank_tab[name]["second_shortest_p_vs_chance_(a posteriori)"] = float(stats.binomtest(k, 500, 0.2).pvalue)
out["length_rank_rule"] = rank_tab

# 공개 500문항이 나머지 4531문항과 같은 길이 분포인지 (대표성): 정렬한 보기 길이 5개의 순서통계량 비교
def order_stats(sel):
    return np.array([np.sort([len(x[o]) for o in OPT]) for x in Q if sel(x)], float)


S_sub = order_stats(lambda x: x["q_uid"] in A)
S_hid = order_stats(lambda x: x["q_uid"] not in A)
ks_res = []
for j in range(5):
    r = stats.ks_2samp(S_sub[:, j], S_hid[:, j])
    ks_res.append({"order_stat_(0=shortest)": j, "mean_sub": float(S_sub[:, j].mean()), "mean_hidden": float(S_hid[:, j].mean()),
                   "ks_stat": float(r.statistic), "ks_p": float(r.pvalue)})
gap_sub = S_sub[:, 1] / np.maximum(S_sub[:, 0], 1)
gap_hid = S_hid[:, 1] / np.maximum(S_hid[:, 0], 1)
out["subset_representativeness"] = {
    "order_stat_ks": ks_res,
    "ratio_2nd_over_shortest_median_sub": float(np.median(gap_sub)),
    "ratio_2nd_over_shortest_median_hidden": float(np.median(gap_hid)),
    "note": "정답이 공개된 500문항은 보기 길이 분포가 비공개 4531문항과 구별된다(모든 순서통계량에서 KS p < 1e-9, 평균 약 10% 더 긺). 500문항은 무작위 부분 표본이 아닐 수 있어 길이 규칙의 효과를 비공개 문항으로 외삽할 수 없다.",
}

# ------------------------------------------------------------ 5. 전체 5031문항 보기 길이 분포(정답 없음)와 질문 중복
allL = np.array([[len(x[o]) for o in OPT] for x in Q], float)
allW = np.array([[len(tok(x[o])) for o in OPT] for x in Q], float)
qtxt = [x["question"].strip().lower() for x in Q]
qc = collections.Counter(qtxt)
stems = collections.Counter(" ".join(tok(x["question"])[:3]) for x in Q)
kw = {
    "overall/overarching": r"overall|overarching|overarch",
    "primary/main/central": r"primary|main|central|key|core",
    "purpose/goal/objective": r"purpose|goal|objective|aim",
    "summarize/describe": r"summar|describe|explain",
    "how many/times (조건 E가 막으려던 빈도 질문)": r"how many|how often|how much|number of times",
}
kwc = {k: sum(1 for t in qtxt if re.search(p, t)) for k, p in kw.items()}
dup_opts = sum(1 for x in Q if len({x[o].strip().lower() for o in OPT}) < 5)
out["all_questions"] = {
    "n": n,
    "unique_question_texts": len(qc),
    "questions_with_a_repeated_text": sum(v for v in qc.values() if v > 1),
    "most_repeated_text_count": qc.most_common(1)[0][1],
    "top_stems_3words": stems.most_common(8),
    "keyword_shares": {k: v / n for k, v in kwc.items()},
    "questions_with_duplicate_options": dup_opts,
    "mean_chars_per_option": float(allL.mean()),
    "mean_words_per_option": float(allW.mean()),
    "median_chars_per_option": float(np.median(allL)),
    "mean_chars_by_position": [float(x) for x in allL.mean(0)],
    "mean_words_question": float(np.mean([len(tok(x["question"])) for x in Q])),
    "share_questions_with_prefix_C_in_option": float(np.mean([any(x[o].startswith("C ") for o in OPT) for x in Q])),
    "bits_chance_accuracy": 0.2,
}

# ------------------------------------------------------------ 6. 표본 수와 구분 가능성 (닫힌 식)
z = stats.norm.ppf(0.975)
zb = stats.norm.ppf(0.8)


def mde_unpaired(nn, p=0.5):
    # 두 독립 정확도 차이 검출 최소값(양측 5%, 검정력 80%)
    return (z + zb) * math.sqrt(2 * p * (1 - p) / nn)


def mde_paired(nn, disc):
    # McNemar 근사: 불일치율 disc일 때 정확도 차 delta를 검출. n*delta^2 = (z*sqrt(disc)+zb*sqrt(disc-delta^2))^2 를 풀이
    lo, hi = 1e-6, disc
    for _ in range(100):
        mid = (lo + hi) / 2
        need = (z * math.sqrt(disc) + zb * math.sqrt(max(disc - mid * mid, 0))) ** 2 / (mid * mid)
        if need > nn:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


tab = {}
for nn in (5031, 500):
    tab[str(nn)] = {
        "wilson_half_width_p0.5": (wilson(nn // 2, nn)[1] - wilson(nn // 2, nn)[0]) / 2,
        "wilson_half_width_p0.3": (wilson(round(0.3 * nn), nn)[1] - wilson(round(0.3 * nn), nn)[0]) / 2,
        "vs_chance_se_at_0.2": math.sqrt(0.2 * 0.8 / nn),
        "chance_detect_threshold_95": 0.2 + z * math.sqrt(0.2 * 0.8 / nn),
        "mde_unpaired_80power": mde_unpaired(nn),
        "mde_paired_disc_0.2": mde_paired(nn, 0.2),
        "mde_paired_disc_0.3": mde_paired(nn, 0.3),
        "mde_paired_disc_0.4": mde_paired(nn, 0.4),
        "mde_paired_disc_0.5": mde_paired(nn, 0.5),
    }
out["power"] = tab
# 군집 보정: 같은 클립 문항 상관 rho를 가정하면 유효 표본 수
out["power"]["effective_n_by_rho"] = {
    str(r): n / (1 + (mbar - 1) * r) for r in (0.0, 0.1, 0.2, 0.3)
}

# ------------------------------------------------------------ 7. 논문 표 6, 7 전사와 우연 수준·표본 오차
# NeurIPS 2023 카메라 레디(paper/paper.pdf) 기준. arXiv v1과 다른 칸은 T6_V1에 둔다.
T6_V1 = {"mPLUG-Owl 5": 31.1, "mPLUG-Owl 10": 29.6, "InternVideo 90": 32.1}
T6 = {  # (모델, 프레임) -> 정확도 %
    "FrozenBiLM 10": 26.4, "FrozenBiLM 90": 26.9,
    "VIOLET 5": 19.9, "VIOLET 75": 19.6,
    "mPLUG-Owl 1": 27.0, "mPLUG-Owl 5": 30.2, "mPLUG-Owl 10": 29.7, "mPLUG-Owl 15": 28.7, "mPLUG-Owl 30": 20.0,
    "InternVideo 10": 31.4, "InternVideo 30": 31.8, "InternVideo 90": 32.0,
}
t6 = {}
for k, v in T6.items():
    for nn in (5031, 500):
        kk = round(v / 100 * nn)
        w = wilson(kk, nn)
        t6.setdefault(k, {})[str(nn)] = {
            "wilson95_pct": [100 * w[0], 100 * w[1]],
            "z_vs_20": (v / 100 - 0.2) / math.sqrt(0.2 * 0.8 / nn),
            "above_chance_at_5pct": (v / 100 - 0.2) / math.sqrt(0.2 * 0.8 / nn) > z,
        }
out["table6_vs_chance"] = t6
# 모델 간: 같은 모델 프레임 수 차이(독립 가정은 보수적이지 않으므로 최소 검출 차이만)
out["table6_pairs"] = {
    "mPLUG 5 vs 10 frames (30.2 vs 29.7) z unpaired n=5031": (0.302 - 0.297) / math.sqrt(2 * 0.3 * 0.7 / 5031),
    "mPLUG 5 vs 10 frames (v1: 31.1 vs 29.6) z unpaired n=5031": (0.311 - 0.296) / math.sqrt(2 * 0.3 * 0.7 / 5031),
    "mPLUG 5 vs 1 frame (30.2 vs 27.0) z unpaired n=5031": (0.302 - 0.270) / math.sqrt(2 * 0.285 * 0.715 / 5031),
    "InternVideo 90 vs 10 frames (32.0 vs 31.4) z unpaired n=5031": (0.320 - 0.314) / math.sqrt(2 * 0.32 * 0.68 / 5031),
    "InternVideo 90 vs mPLUG 5 (32.0 vs 30.2) z unpaired n=5031": (0.320 - 0.302) / math.sqrt(2 * 0.31 * 0.69 / 5031),
    "InternVideo 90 vs mPLUG 5 z unpaired n=500": (0.320 - 0.302) / math.sqrt(2 * 0.31 * 0.69 / 500),
}
# 사람: 시간 길이로 문항 수 추정, 보고된 소수 첫째 자리 값이 가능한 (k, n) 조합
H7 = {"180 frames": 67.2, "<1 min": 67.0, "<3 min": 68.0, "No constraint": 75.1, "Video->Text": 76.2}
feas = {}
for name, val in H7.items():
    ns = [nn for nn in range(60, 260) if any(abs(round(100 * k / nn, 1) - val) < 1e-9 for k in range(nn + 1))]
    feas[name] = {"possible_n_in_60_259": len(ns), "n_100_possible": 100 in ns, "n_180_possible": 180 in ns,
                  "min_n": ns[0] if ns else None, "small_n_candidates": ns[:6]}
out["human_n_feasibility"] = feas
out["human_wilson"] = {
    "n=100 acc 67%": wilson(67, 100), "n=100 acc 68%": wilson(68, 100),
    "n=100 acc 75%": wilson(75, 100), "n=100 acc 76%": wilson(76, 100),
    "diff_noconstraint_vs_video_to_text_se_(n=100 each, unpaired)": math.sqrt(0.751 * 0.249 / 100 + 0.762 * 0.238 / 100),
    "diff_1min_vs_nocon_z_unpaired": (0.751 - 0.67) / math.sqrt(0.751 * 0.249 / 100 + 0.67 * 0.33 / 100),
    "human_best_vs_model_best_gap_pp": 76.2 - 32.0,
}
out["human_n_note"] = "카메라 레디: 모든 사람 정확도가 5시간(3분 클립 100문항) 기준. arXiv v1은 No constraint만 9시간(180문항). 67.2, 75.1, 76.2%는 100문항의 정수 정답 수로는 만들 수 없으므로 주석자 10명의 평균(또는 문항당 여러 응답)일 가능성이 높고, 독립 문항 수는 여전히 100이라 신뢰구간은 n=100으로 계산한다."


# ------------------------------------------------------------ 9. 카메라 레디 부록 8-9: 86클립 인증서 범주별 정확도, 인증서 표집
cat = {"A_30-75s": (37, 0.35), "B_75-133s": (35, 0.20), "C_133-180s": (14, 0.20)}
feas9 = {}
for k, (nn, a) in cat.items():
    ks_ = [kk for kk in range(nn + 1) if abs(round(100 * kk / nn) - round(100 * a)) <= 0 or abs(100 * kk / nn - 100 * a) < 1.0]
    feas9[k] = {"n": nn, "reported_pct": 100 * a, "integer_counts_within_1pp": ks_,
                "closest_possible_pct": [round(100 * kk / nn, 1) for kk in ks_]}
out["supp8_cert_categories"] = {
    "n_total": 37 + 35 + 14,
    "feasibility": feas9,
    "total_correct_if_reported_exact_(non-integer)": 37 * 0.35 + 35 * 0.20 + 14 * 0.20,
    "implied_overall_pct_from_categories": 100 * (37 * 0.35 + 35 * 0.20 + 14 * 0.20) / 86,
    "paper_uniform_5frame_overall_pct": 24.7,
    "paper_certificate_sampled_pct": 31.7,
    "integer_counts_for_24.7_in_86": [(kk, round(100 * kk / 86, 2)) for kk in (21, 22)],
    "integer_counts_for_31.7_in_86": [(kk, round(100 * kk / 86, 2)) for kk in (27, 28)],
    "z_cert_sampling_vs_uniform_unpaired": (0.317 - 0.247) / math.sqrt(2 * 0.282 * 0.718 / 86),
    "wilson95_pct_31.7_n86": [100 * v for v in wilson(27, 86)],
    "wilson95_pct_24.7_n86": [100 * v for v in wilson(21, 86)],
    "fisher_A_vs_BC_p_(13/37 vs 10/49)": float(stats.fisher_exact([[13, 24], [10, 39]])[1]),
    "fisher_A_vs_BC_p_(13/37 vs 9/49, 3->2 of 14)": float(stats.fisher_exact([[13, 24], [9, 40]])[1]),
    "A_vs_chance_p_(13/37)": float(stats.binomtest(13, 37, 0.2).pvalue),
    "B_vs_chance_p_(7/35)": float(stats.binomtest(7, 35, 0.2).pvalue),
    "C_vs_chance_p_(3/14)": float(stats.binomtest(3, 14, 0.2).pvalue),
    "iou_agreement_pct": 54.3,
    "median_cert_sec_reported": 100,
}

# ------------------------------------------------------------ 10. 이후 모델 점수(2차 자료)와 구분 가능성
# 출처: Qwen2-VL 표 4, Qwen2.5-VL 표 8, LLaVA-OneVision 표 5(이 저장소의 해당 폴더 분석에서 확인한 값), 평가 집합(전체/500)은 표에 적혀 있지 않음
LB = {"GPT-4o": 72.2, "Gemini 1.5 Pro (Qwen2.5-VL 표)": 71.2, "Gemini 1.5 Pro (Qwen2-VL 표)": 63.2,
      "Qwen2-VL-72B": 77.9, "Qwen2.5-VL-72B": 76.2, "Qwen2-VL-7B": 66.7, "Qwen2.5-VL-7B": 65.0, "LLaVA-OV-72B": 62.0, "LLaVA-OV-7B": 60.1}
def zdiff(a, b, nn):
    pbar = (a + b) / 200
    return abs(a - b) / 100 / math.sqrt(2 * pbar * (1 - pbar) / nn)
out["later_scores"] = {
    "scores_pct": LB,
    "z_qwen2vl72_vs_qwen25vl72_unpaired_n5031": zdiff(77.9, 76.2, 5031),
    "z_qwen2vl72_vs_qwen25vl72_unpaired_n500": zdiff(77.9, 76.2, 500),
    "z_gpt4o_vs_qwen25vl72_unpaired_n5031": zdiff(72.2, 76.2, 5031),
    "z_gpt4o_vs_qwen25vl72_unpaired_n500": zdiff(72.2, 76.2, 500),
    "z_qwen2vl72_vs_human_751_unpaired_n5031_vs_100": abs(0.779 - 0.751) / math.sqrt(0.779 * 0.221 / 5031 + 0.751 * 0.249 / 100),
    "wilson95_qwen2vl72_n5031": [100 * v for v in wilson(round(0.779 * 5031), 5031)],
    "wilson95_qwen2vl72_n500": [100 * v for v in wilson(round(0.779 * 500), 500)],
    "mde_paired_disc_0.2_n5031_pp": 100 * mde_paired(5031, 0.2),
    "years_from_paper_best_32_to_77.9": "2023-08 -> 2024-09",
}

# ------------------------------------------------------------ 8. 배율 산술 (논문 그림 3과 요약의 서로 다른 배율)
out["ratio_claims"] = {
    "abstract": "5.7x vs second closest, 10x-100x vs any other",
    "intro_contrib": "5.7x vs second, 25x-100x vs all other",
    "conclusion": "5.7x vs next longest, 25x-100x vs all other",
    "fig1_caption": "5x vs closest second, 10x-100x",
    "median_100s_over_5.7": 100 / 5.7,
    "median_100s_over_5": 100 / 5,
    "min_cert_by_construction_sec": 30,
}

json.dump(out, open(os.path.join(HERE, "egoschema_check_results.json"), "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: out[k] for k in ("structure", "survival_binomial", "answer_position")}, indent=1, ensure_ascii=False, default=float))
