"""개선책 두 가지를 공개 자료로 다시 계산한다.
(1) 체크포인트 평균: 표 6의 결정 정확도(150M -> 1B), 과제별 부트스트랩 구간(25개 코퍼스 복원추출)
(2) 부분집합 선택(MMLU): 논문 방식(선택에 쓰는 1B 점수 = 평가 대상)과 누수 없는 방식(150M 점수로 선택, 코퍼스 반분 교차 적합)을 비교
실제 공개 점수의 재표집(부트스트랩·순열)만 쓴다. 합성 자료 시뮬레이션은 없다."""
import json, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy.stats import hypergeom

dd = load_core(["datadecide"])
tab = json.load(open(ROOT / "analysis" / "paper_tables.json"))
rng = np.random.default_rng(20250813)

NAME2TASK = {"ARC Challenge": "arc_challenge", "HellaSwag": "hellaswag", "ARC Easy": "arc_easy", "MMLU": "mmlu", "AutoBencher": "autobencher",
             "MMLU Pro": "mmlu_pro", "AGI Eval": "agi_eval", "MedMCQA": "medmcqa", "Jeopardy": "jeopardy", "TriviaQA": "triviaqa",
             "OpenBookQA": "openbookqa", "SocialIQA": "socialiqa", "PIQA": "piqa", "CommonsenseQA": "csqa", "BoolQ": "boolq", "SQuAD": "squad",
             "DROP": "drop", "WinoGrande": "winogrande", "All 30-Task Avg.": "multitask_all", "Knowledge 19-Task Avg.": "multitask_knowledge"}

def variants(task, metric):
    _, A = dd_array(dd, task, "150M", metric); _, B = dd_array(dd, task, "1B", metric)
    if np.isnan(A).any() or np.isnan(B).any():
        return None
    sf, tf = A[:, -1], B[:, -1]
    sa, ta = A.mean(1), B.mean(1)
    return dict(final=(sf, tf), pred=(sa, tf), target=(sf, ta), both=(sa, ta), A=A, B=B)

def single_expected(A, B):
    """마지막 5개 체크포인트 중 작은 모델·큰 모델 체크포인트를 하나씩 고르는 25가지 조합의 결정 정확도 평균 (논문 '단일 체크포인트' 열의 결정적 대응물)"""
    return float(np.mean([decision_acc(A[:, i], B[:, j]) for i in range(A.shape[1]) for j in range(B.shape[1])]))

def agree_single_expected(A, B):
    return np.mean([agree_matrix(A[:, i], B[:, j]) for i in range(A.shape[1]) for j in range(B.shape[1])], axis=0)

def agree_matrix(s, t):
    return (np.sign(s[:, None] - s[None, :]) == np.sign(t[:, None] - t[None, :]))

def boot_delta(v, B=1000):
    a0 = agree_single_expected(v["A"], v["B"]); a1 = agree_matrix(*v["both"])
    n = len(a0); out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        i, j = np.meshgrid(idx, idx, indexing="ij"); m = (idx[:, None] != idx[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :])
        out.append(100 * (a1[i[m], j[m]].mean() - a0[i[m], j[m]].mean()))
    return np.percentile(out, [2.5, 97.5])

# ---- (1) 체크포인트 평균 ----
res = {"averaging": {}}
cmp_rows = []
for name, task in NAME2TASK.items():
    for metric, key, off in [("logits_per_byte_corr", "BPB", 0), ("primary_score", "primary", 4)]:
        v = variants(task, metric)
        if v is None:
            continue
        mine = [100 * decision_acc(*v[k]) for k in ("final", "pred", "target", "both")]
        single = 100 * single_expected(v["A"], v["B"])
        paper = tab["table6"].get(name)
        if paper is None:
            continue
        paper = paper[off:off + 4]
        d = mine[3] - single
        lo, hi = boot_delta(v) if name not in ("All 30-Task Avg.", "Knowledge 19-Task Avg.") else (np.nan, np.nan)
        cmp_rows.append(dict(task=name, metric=key, mine=[round(x, 2) for x in mine], paper=paper, single_expected=round(single, 2), both_matches_paper=bool(abs(mine[3] - paper[3]) <= 0.01),
                             max_abs_diff=round(float(np.max(np.abs(np.array(mine) - np.array(paper)))), 2),
                             paper_delta_both_minus_final=round(paper[3] - paper[0], 2),
                             delta_both_minus_final=round(d, 2), ci_lo=round(float(lo), 2), ci_hi=round(float(hi), 2)))
res["averaging"]["rows"] = cmp_rows
df = pd.DataFrame(cmp_rows)
ind = df[~df.task.isin(["All 30-Task Avg.", "Knowledge 19-Task Avg."])]
for key in ("BPB", "primary"):
    d = ind[ind.metric == key]
    res["averaging"][key] = dict(n_tasks=int(len(d)), both_column_exact_match=int(d.both_matches_paper.sum()),
                                 paper_n_improve=int((d.paper_delta_both_minus_final > 0).sum()), paper_n_worse=int((d.paper_delta_both_minus_final < 0).sum()), paper_n_same=int((d.paper_delta_both_minus_final == 0).sum()),
                                 paper_mean_delta=float(d.paper_delta_both_minus_final.mean()),
                                 mean_delta=float(d.delta_both_minus_final.mean()), n_improve=int((d.delta_both_minus_final > 0).sum()),
                                 n_worse=int((d.delta_both_minus_final < 0).sum()), n_same=int((d.delta_both_minus_final == 0).sum()),
                                 n_ci_excludes_0=int(((d.ci_lo > 0) | (d.ci_hi < 0)).sum()),
                                 max_delta=float(d.delta_both_minus_final.max()), min_delta=float(d.delta_both_minus_final.min()))
# 과제 단위 부트스트랩: 평균 개선폭의 구간
for key in ("BPB", "primary"):
    d = ind[ind.metric == key].delta_both_minus_final.to_numpy()
    bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    res["averaging"][key]["mean_delta_task_bootstrap_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
# 한 쌍 = 한 코퍼스 쌍. 300쌍 중 한 쌍이 뒤집히면 0.33 pp
res["averaging"]["one_pair_pp"] = 100 / 300

# ---- (1b) 30과제 평균을 직접 만들어 표 6의 'All 30-Task Avg.' 행을 설명한다 ----
T30 = {"arc_challenge": 1, "hellaswag": 1, "arc_easy": 1, "mmlu": 1, "autobencher": 1, "mmlu_pro": 1, "agi_eval": 1, "medmcqa": 1, "jeopardy": 1, "triviaqa": 1,
       "openbookqa": 1, "socialiqa": 1, "piqa": 1, "csqa": 1, "boolq": 1, "squad": 1, "drop": 1, "winogrande": 1, "BBH": 1,
       "minerva_math_500": 0, "minerva": 0, "gsm_symbolic_p1": 0, "gsm_symbolic_p2": 0, "gsm_plus": 0, "gsm_symbolic_main": 0, "gsm8k": 0,
       "codex_humanevalplus": 0, "codex_humaneval": 0, "mbpp": 0, "mbppplus": 0}
bbh = sorted(t for t in dd.task.unique() if t.startswith("bbh_"))
def task_mat(size, task, metric):
    if task == "BBH":
        mats = [task_mat(size, t, metric) for t in bbh]; return np.mean(mats, axis=0)
    _, A = dd_array(dd, task, size, metric)
    if np.isnan(A).any():  # 체크포인트가 하나뿐인 과제는 마지막 값을 5칸에 복제
        A = np.repeat(A[:, [-1]], A.shape[1], axis=1)
    return A
res["avg30"] = {}
for metric, key, off in [("logits_per_byte_corr", "BPB", 0), ("primary_score", "primary", 4)]:
    out = {}
    for label, tasks_ in [("all30", list(T30)), ("know19", [t for t, k in T30.items() if k == 1])]:
        A = np.mean([task_mat("150M", t, metric) for t in tasks_], axis=0); B = np.mean([task_mat("1B", t, metric) for t in tasks_], axis=0)
        v = dict(final=(A[:, -1], B[:, -1]), pred=(A.mean(1), B[:, -1]), target=(A[:, -1], B.mean(1)), both=(A.mean(1), B.mean(1)))
        out[label] = dict(mine=[round(100 * decision_acc(*v[k]), 2) for k in ("final", "pred", "target", "both")], single_expected=round(100 * single_expected(A, B), 2),
                          paper=tab["table6"]["All 30-Task Avg." if label == "all30" else "Knowledge 19-Task Avg."][off:off + 4])
    res["avg30"][key] = out

# ---- (2) MMLU 부분집합 선택 ----
sub = sorted(t for t in dd.task.unique() if t.startswith("mmlu_") and ":mc" not in t and not t.startswith("mmlu_pro"))
def sub_arrays(size):
    out = []
    for t in sub:
        _, A = dd_array(dd, t, size); out.append(A)
    return np.stack(out)  # [subtask, mix, ckpt]
S150, S1B = sub_arrays("150M"), sub_arrays("1B")
assert not np.isnan(S150).any() and not np.isnan(S1B).any()
nsub = len(sub)

def subtask_snr(S):  # S: [subtask, mix, ckpt] -> 과제별 SNR (신호 = 상대 표준편차(그림 코드), 잡음 = 모델별 표준편차 평균/평균)
    out = []
    for A in S:
        fin = A[:, -1]
        out.append((fin.std() / fin.mean()) / (np.mean(A.std(1, ddof=1)) / A.mean()))
    return np.array(out)

def curve_da(order, Ssmall, Starget, mixes=None):
    """order 순서로 하위과제를 하나씩 더하며 (매크로 평균) 결정 정확도 곡선을 계산한다."""
    das = []
    for k in range(1, len(order) + 1):
        s = Ssmall[order[:k]][:, :, -1].mean(0); t = Starget[order[:k]][:, :, -1].mean(0)
        if mixes is not None:
            s, t = s[mixes], t[mixes]
        das.append(decision_acc(s, t))
    return np.array(das)

def curve_snr(order, S):
    A = S[order[:0 + len(order)]]
    return None

def snr_of_subset(idx, S):
    M = S[idx].mean(0)  # [mix, ckpt] 매크로 평균
    fin = M[:, -1]
    return (fin.std() / fin.mean()) / (np.mean(M.std(1, ddof=1)) / M.mean())

snr1b = subtask_snr(S1B); snr150 = subtask_snr(S150)
order_paper = np.argsort(-snr1b); order150 = np.argsort(-snr150)
da_paper = curve_da(order_paper, S150, S1B); da150 = curve_da(order150, S150, S1B)
full_da = da_paper[-1]
snr_curve = np.array([snr_of_subset(order_paper[:k], S1B) for k in range(1, nsub + 1)])
perm_da = []; perm_snr = []
for _ in range(200):
    o = rng.permutation(nsub)
    perm_da.append(curve_da(o, S150, S1B)); perm_snr.append([snr_of_subset(o[:k], S1B) for k in (8, 16, 24, nsub)])
perm_da = np.array(perm_da)
k16 = 16
res["subset"] = dict(
    n_subtasks_available=nsub, full_SNR_1B=float(snr_curve[-1]), SNR_1B_top16=float(snr_curve[k16 - 1]), SNR_1B_max=float(snr_curve.max()), k_at_max=int(snr_curve.argmax() + 1),
    full_DA=float(full_da), DA_top16_paper_style=float(da_paper[k16 - 1]), DA_top16_by_150M_SNR=float(da150[k16 - 1]),
    random16_DA_mean=float(perm_da[:, k16 - 1].mean()), random16_DA_sd=float(perm_da[:, k16 - 1].std()),
    random16_DA_p95=float(np.percentile(perm_da[:, k16 - 1], 95)),
    paper_style_best_k=int(da_paper.argmax() + 1), paper_style_best_DA=float(da_paper.max()),
    frac_random16_ge_paper_style=float((perm_da[:, k16 - 1] >= da_paper[k16 - 1]).mean()),
    frac_random16_ge_150M_style=float((perm_da[:, k16 - 1] >= da150[k16 - 1]).mean()),
    snr_150M_vs_1B_subtask_spearman=float(pd.Series(snr1b).corr(pd.Series(snr150), method="spearman")))

# 교차 적합: 25개 코퍼스를 반으로 나눠 한쪽(A)으로 하위과제 SNR(1B)을 구해 순서를 정하고 다른 쪽(B)의 쌍으로 결정 정확도를 평가
gains_cf, gains_in = [], []
cf_k16 = []; cf_full = []; cf_rand16 = []
for _ in range(100):
    perm = rng.permutation(25); A_idx, B_idx = np.sort(perm[:12]), np.sort(perm[12:])
    for tr, te in ((A_idx, B_idx), (B_idx, A_idx)):
        o = np.argsort(-subtask_snr(S1B[:, tr, :]))
        s16 = S150[o[:16]][:, :, -1].mean(0)[te]; t16 = S1B[o[:16]][:, :, -1].mean(0)[te]
        sf = S150[:, :, -1].mean(0)[te]; tf = S1B[:, :, -1].mean(0)[te]
        r = rng.permutation(nsub)[:16]
        sr = S150[r][:, :, -1].mean(0)[te]; tr_ = S1B[r][:, :, -1].mean(0)[te]
        cf_k16.append(decision_acc(s16, t16)); cf_full.append(decision_acc(sf, tf)); cf_rand16.append(decision_acc(sr, tr_))
        # 같은 시험 쌍에서 '선택에 시험 코퍼스도 썼을 때'(누수)
        o_in = np.argsort(-subtask_snr(S1B[:, te, :]))
        s_in = S150[o_in[:16]][:, :, -1].mean(0)[te]; t_in = S1B[o_in[:16]][:, :, -1].mean(0)[te]
        gains_in.append(decision_acc(s_in, t_in) - decision_acc(sf, tf))
        gains_cf.append(decision_acc(s16, t16) - decision_acc(sf, tf))
res["subset"]["cross_fit"] = dict(n_splits=200, test_pairs_per_split=66,
    DA_full_mean=float(np.mean(cf_full)), DA_top16_selected_on_other_half_mean=float(np.mean(cf_k16)), DA_random16_mean=float(np.mean(cf_rand16)),
    gain_top16_minus_full_crossfit_mean_pp=float(100 * np.mean(gains_cf)), gain_crossfit_sd_pp=float(100 * np.std(gains_cf)),
    gain_top16_minus_full_leaky_mean_pp=float(100 * np.mean(gains_in)),
    gain_crossfit_minus_random_pp=float(100 * (np.mean(cf_k16) - np.mean(cf_rand16))))
res["subset"]["paper_claim_gain_pp"] = 2.6
res["subset"]["gain_paper_style_pp"] = float(100 * (da_paper[k16 - 1] - full_da))
res["subset"]["gain_150M_selected_pp"] = float(100 * (da150[k16 - 1] - full_da))

# 순서를 고정한 채 코퍼스 부트스트랩: top16 - 전체 의 결정 정확도 차이 구간
def boot_gain(order, B=2000):
    s16 = S150[order[:16]][:, :, -1].mean(0); t16 = S1B[order[:16]][:, :, -1].mean(0)
    sf = S150[:, :, -1].mean(0); tf = S1B[:, :, -1].mean(0)
    a16 = agree_matrix(s16, t16); af = agree_matrix(sf, tf); n = 25; out = []
    iu = np.arange(n)[:, None] < np.arange(n)[None, :]
    for _ in range(B):
        idx = rng.integers(0, n, n); i, j = np.meshgrid(idx, idx, indexing="ij"); m = (idx[:, None] != idx[None, :]) & iu
        out.append(100 * (a16[i[m], j[m]].mean() - af[i[m], j[m]].mean()))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
res["subset"]["gain_paper_style_boot_ci_pp"] = boot_gain(order_paper)
res["subset"]["gain_150M_selected_boot_ci_pp"] = boot_gain(order150)

# MMLU Redux 겹침: 57개 중 오류 5% 이상 20개 가운데 SNR 하위 20개에 든 것이 10개
N, K, n_draw, obs = 57, 20, 20, 10
res["redux_overlap"] = dict(N=N, K=K, draw=n_draw, observed=obs, expected=K * n_draw / N, p_ge_obs=float(hypergeom.sf(obs - 1, N, K, n_draw)))
res["subset"]["curves"] = dict(k=list(range(1, nsub + 1)), da_paper_style=[float(x) for x in da_paper], da_150M_selected=[float(x) for x in da150],
                               da_random_mean=[float(x) for x in perm_da.mean(0)], da_random_sd=[float(x) for x in perm_da.std(0)], snr_1B_paper_style=[float(x) for x in snr_curve])
res["peak_rss_mb"] = peak_mb()
json.dump(res, open(ROOT / "analysis" / "recompute_interventions_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({"averaging_summary": {k: res["averaging"][k] for k in ("BPB", "primary")}, "subset": res["subset"], "redux": res["redux_overlap"], "rss": res["peak_rss_mb"]}, indent=1, ensure_ascii=False))
for r in cmp_rows: print(r)
