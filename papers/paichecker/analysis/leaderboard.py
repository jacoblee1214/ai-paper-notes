"""PAIChecker(arXiv:2607.28587) RQ2: 오정렬 68문항을 뺀 리더보드 재순위와 유의성을 공개 라벨 파일로 다시 계산한다.

입력: data/swe-bench-analysis.csv (저장소 labelled_data/, 500문항 x 131 에이전트 해결 여부, 사람 라벨, 난이도)
출력: analysis/leaderboard_results.json, analysis/leaderboard_agents.csv
실행: python3 -I analysis/leaderboard.py   (논문 폴더에서, tools/memguard.sh 1024 로 감싼다. 시드 고정)
"""
import csv, json, math, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
csv.field_size_limit(10**9)
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "swe-bench-analysis.csv"), encoding="utf-8-sig")) if r["instance_id"]]
keys = list(rows[0].keys())
agents = keys[keys.index("environment_setup_commit") + 1: keys.index("number_of_resolved_agents")]
N, A = len(rows), len(agents)
M = np.array([[r[a] == "yes" for a in agents] for r in rows], dtype=np.int8)  # N x A
mis = np.array([r["label"].strip() != "No Misalignment" for r in rows])
diff = [r["difficulty"] for r in rows]
nres = M.sum(1)
assert (nres == np.array([int(r["number_of_resolved_agents"]) for r in rows])).all()
rng = np.random.default_rng(20261207)
out = dict(N=N, A=A, n_mis=int(mis.sum()))


def rank_ord(p):  # 1 = 최고, 동률은 열 순서로 깸 (논문이 동률 처리를 적지 않음)
    order = np.argsort(-p, kind="stable")
    r = np.empty(len(p), int); r[order] = np.arange(1, len(p) + 1)
    return r


def rank_min(p):  # 동률은 같은 순위(경쟁 순위)
    return np.array([1 + int((p > x).sum()) for x in p])

p_all = M.mean(0) * 100
p_al = M[~mis].mean(0) * 100
d = p_al - p_all
out["pass_rate"] = dict(all_mean=round(float(p_all.mean()), 2), aligned_mean=round(float(p_al.mean()), 2), mean_gain_pp=round(float(d.mean()), 2),
                        gain_min=round(float(d.min()), 2), gain_max=round(float(d.max()), 2), gain_sd=round(float(d.std(ddof=1)), 3),
                        top_all=round(float(p_all.max()), 1), top_aligned=round(float(p_al.max()), 1))
for nm, fn in [("ordinal", rank_ord), ("min", rank_min)]:
    r0_, r1_ = fn(p_all), fn(p_al)
    ch = int((r0_ != r1_).sum())
    top10_ = np.argsort(-p_all, kind="stable")[:10]
    top10_ch = int((r0_[top10_] != r1_[top10_]).sum())
    shift = r0_ - r1_  # + = 올라감
    out[f"rank_{nm}"] = dict(n_changed=ch, pct_changed=round(100 * ch / A, 1), top10_changed=top10_ch,
                             max_up=int(shift.max()), max_down=int(shift.min()),
                             within_2=int((np.abs(shift) <= 2).sum()), improved=int((shift > 0).sum()), dropped=int((shift < 0).sum()))
tau, tau_p = stats.kendalltau(p_all, p_al)
rho, _ = stats.spearmanr(p_all, p_al)
out["rank_corr_orig_vs_aligned"] = dict(kendall_tau=round(float(tau), 4), spearman=round(float(rho), 4))
out["ties"] = dict(n_distinct_pass_rates_all=int(len(set(np.round(p_all, 6)))), n_distinct_pass_rates_aligned=int(len(set(np.round(p_al, 6)))))

names = np.array(agents)
r0, r1 = rank_ord(p_all), rank_ord(p_al)
ordx = np.argsort(r0)
agent_tab = [dict(agent=str(names[i]), rank_all=int(r0[i]), rank_aligned=int(r1[i]), pass_all=round(float(p_all[i]), 1), pass_aligned=round(float(p_al[i]), 2),
                  gain=round(float(d[i]), 2)) for i in ordx]
out["named_outliers"] = {k: next(x for x in agent_tab if k in x["agent"]) for k in ["ugaiforge", "Bracket", "autocoderover-v2.1"]}
out["top10"] = agent_tab[:10]
with open(os.path.join(HERE, "leaderboard_agents.csv"), "w") as f:
    w = csv.writer(f); w.writerow(["agent", "rank_all", "rank_aligned", "pass_all", "pass_aligned", "gain_pp"])
    for x in agent_tab:
        w.writerow([x["agent"], x["rank_all"], x["rank_aligned"], x["pass_all"], x["pass_aligned"], x["gain"]])

# ---- 그림 2, 41.2%, 5.7%
nev = nres == 0
out["never_resolved"] = dict(n=int(nev.sum()), mis=int((nev & mis).sum()), pct=round(100 * int((nev & mis).sum()) / int(nev.sum()), 1))
gt100 = nres > 100
out["gt100"] = dict(n=int(gt100.sum()), mis=int((gt100 & mis).sum()), pct=round(100 * int((gt100 & mis).sum()) / int(gt100.sum()), 1))
edges = [0, 1, 11, 31, 61, 101, 132]
buck = []
for lo_, hi_ in zip(edges[:-1], edges[1:]):
    s = (nres >= lo_) & (nres < hi_)
    k = int((s & mis).sum()); n = int(s.sum())
    ci = stats.binomtest(k, n).proportion_ci(method="wilson") if n else None
    buck.append(dict(range=f"{lo_}-{hi_-1}", n=n, mis=k, pct=round(100 * k / n, 1) if n else None,
                     ci95=[round(100 * ci.low, 1), round(100 * ci.high, 1)] if n else None))
out["buckets"] = buck
ci_nev = stats.binomtest(int((nev & mis).sum()), int(nev.sum())).proportion_ci(method="wilson")
out["never_resolved"]["ci95"] = [round(100 * ci_nev.low, 1), round(100 * ci_nev.high, 1)]
ci_g = stats.binomtest(int((gt100 & mis).sum()), int(gt100.sum())).proportion_ci(method="wilson")
out["gt100"]["ci95"] = [round(100 * ci_g.low, 1), round(100 * ci_g.high, 1)]
rho_s, p_s = stats.spearmanr(nres, mis)
u = stats.mannwhitneyu(nres[mis], nres[~mis], alternative="two-sided")
auc = float(u.statistic / (mis.sum() * (~mis).sum()))
out["trend"] = dict(spearman_nres_vs_mis=round(float(rho_s), 3), spearman_p=float(p_s), mean_nres_mis=round(float(nres[mis].mean()), 1),
                    mean_nres_aligned=round(float(nres[~mis].mean()), 1), median_mis=float(np.median(nres[mis])), median_aligned=float(np.median(nres[~mis])),
                    auc_mis_gt_aligned=round(auc, 3), mw_p=float(u.pvalue))
levels = sorted(set(diff))
num = den = 0.0; strata = []
for lv in levels:
    s = np.array([x == lv for x in diff])
    a = int((s & mis & nev).sum()); b = int((s & mis & ~nev).sum()); c = int((s & ~mis & nev).sum()); dd = int((s & ~mis & ~nev).sum())
    n_ = a + b + c + dd
    if n_ == 0:
        continue
    strata.append(dict(difficulty=lv or "(빈칸)", n=n_, mis_never=a, mis_solved=b, al_never=c, al_solved=dd))
    num += a * dd / n_; den += b * c / n_
out["mh_never_resolved"] = dict(strata=strata, mh_or=round(num / den, 2) if den else None)
a = int((mis & nev).sum()); b = int((mis & ~nev).sum()); c = int((~mis & nev).sum()); dd = int((~mis & ~nev).sum())
orr, fp = stats.fisher_exact([[a, b], [c, dd]])
out["crude_never_resolved"] = dict(table=[a, b, c, dd], odds_ratio=round(float(orr), 2), fisher_p=float(fp))
lvmean = {}
for lv in levels:
    s = np.array([x == lv for x in diff])
    if (s & mis).sum() and (s & ~mis).sum():
        lvmean[lv or "(빈칸)"] = dict(n_mis=int((s & mis).sum()), n_al=int((s & ~mis).sum()), mean_res_mis=round(float(nres[s & mis].mean()), 1), mean_res_al=round(float(nres[s & ~mis].mean()), 1))
out["difficulty_stratified_mean_resolved"] = lvmean
lab = [r["label"] for r in rows]
pat = {}
for P in ["SC", "DP", "IS", "FP", "UL"]:
    s = np.array([any(t.strip().startswith(P) for t in l.split(",")) for l in lab])
    if s.sum():
        pat[P] = dict(n=int(s.sum()), mean_nres=round(float(nres[s].mean()), 1), never=int((s & nev).sum()))
out["by_pattern"] = pat
out["aligned_mean_nres"] = round(float(nres[~mis].mean()), 1)

# ---- (1) 무작위 68문항 제거 영가설
B = 4000
top10_idx = np.argsort(-p_all, kind="stable")[:10]


def stats_for_removed(rem):
    keep = np.ones(N, bool); keep[rem] = False
    p1 = M[keep].mean(0) * 100
    rk = rank_ord(p1)
    t = stats.kendalltau(p_all, p1)[0]
    return int((rk != r0).sum()), int((rk[top10_idx] != r0[top10_idx]).sum()), float(t), float((p1 - p_all).mean()), float((p1 - p_all).std(ddof=1)), float(np.abs(rk - r0).mean())

obs = stats_for_removed(np.where(mis)[0])
null = np.array([stats_for_removed(rng.choice(N, int(mis.sum()), replace=False)) for _ in range(B)])


def pcmp(arr, x, col, sign):
    return float((1 + ((arr[:, col] * sign) >= (x * sign)).sum()) / (len(arr) + 1))

out["null_random_removal"] = dict(
    B=B,
    observed=dict(n_changed=obs[0], top10_changed=obs[1], kendall_tau=round(obs[2], 4), mean_gain=round(obs[3], 3), sd_gain=round(obs[4], 3), mean_abs_shift=round(obs[5], 3)),
    null_mean=dict(n_changed=round(float(null[:, 0].mean()), 1), top10_changed=round(float(null[:, 1].mean()), 2), kendall_tau=round(float(null[:, 2].mean()), 4),
                   mean_gain=round(float(null[:, 3].mean()), 3), sd_gain=round(float(null[:, 4].mean()), 3), mean_abs_shift=round(float(null[:, 5].mean()), 3)),
    null_q=dict(n_changed=[float(np.percentile(null[:, 0], q)) for q in (2.5, 50, 97.5)], kendall_tau=[round(float(np.percentile(null[:, 2], q)), 4) for q in (2.5, 50, 97.5)],
                mean_abs_shift=[round(float(np.percentile(null[:, 5], q)), 3) for q in (2.5, 50, 97.5)], gain=[round(float(np.percentile(null[:, 3], q)), 3) for q in (2.5, 50, 97.5)]),
    p_n_changed_ge=pcmp(null, obs[0], 0, 1), p_top10_ge=pcmp(null, obs[1], 1, 1), p_tau_le=pcmp(null, obs[2], 2, -1), p_abs_shift_ge=pcmp(null, obs[5], 5, 1), p_gain_ge=pcmp(null, obs[3], 3, 1))

# ---- (2) 난이도 맞춘 제거: 오정렬 문항 대신 해결 에이전트 수가 비슷한 정렬 문항 68개를 제거
al_idx = np.where(~mis)[0]; mi_idx = np.where(mis)[0]


def matched_sample():
    avail = set(al_idx.tolist()); pick = []
    for i in rng.permutation(mi_idx):
        cand = sorted(avail, key=lambda j: (abs(int(nres[j]) - int(nres[i])), rng.random()))[:5]
        j = cand[int(rng.integers(len(cand)))]
        avail.remove(j); pick.append(j)
    return np.array(pick)

Bm = 1000
nullm = np.array([stats_for_removed(matched_sample()) for _ in range(Bm)])
out["null_matched_removal"] = dict(
    B=Bm, matched_on="해결 에이전트 수(가장 가까운 5개 후보 중 무작위, 오정렬 문항 대신 정렬 문항 68개를 제거)",
    null_mean=dict(n_changed=round(float(nullm[:, 0].mean()), 1), top10_changed=round(float(nullm[:, 1].mean()), 2), kendall_tau=round(float(nullm[:, 2].mean()), 4),
                   mean_gain=round(float(nullm[:, 3].mean()), 3), sd_gain=round(float(nullm[:, 4].mean()), 3), mean_abs_shift=round(float(nullm[:, 5].mean()), 3)),
    null_q=dict(n_changed=[float(np.percentile(nullm[:, 0], q)) for q in (2.5, 50, 97.5)], kendall_tau=[round(float(np.percentile(nullm[:, 2], q)), 4) for q in (2.5, 50, 97.5)],
                mean_abs_shift=[round(float(np.percentile(nullm[:, 5], q)), 3) for q in (2.5, 50, 97.5)], gain=[round(float(np.percentile(nullm[:, 3], q)), 3) for q in (2.5, 50, 97.5)]),
    p_n_changed_ge=pcmp(nullm, obs[0], 0, 1), p_top10_ge=pcmp(nullm, obs[1], 1, 1), p_tau_le=pcmp(nullm, obs[2], 2, -1), p_abs_shift_ge=pcmp(nullm, obs[5], 5, 1), p_gain_ge=pcmp(nullm, obs[3], 3, 1))

# ---- (3) 부트스트랩: 문항 재표집(오정렬 플래그 동반)
Bb = 2000
R_all = np.empty((Bb, A), np.int16); R_chg = np.empty((Bb, A), np.int16); G = np.empty((Bb, A), np.float32)
for b in range(Bb):
    s = rng.integers(0, N, N)
    Ms, ms = M[s], mis[s]
    pa = Ms.mean(0); pl = Ms[~ms].mean(0)
    ra = rank_ord(pa); rl = rank_ord(pl)
    R_all[b] = ra; R_chg[b] = ra - rl; G[b] = (pl - pa) * 100
lo = np.percentile(R_all, 2.5, axis=0); hi = np.percentile(R_all, 97.5, axis=0)
width = hi - lo
shift_obs = (r0 - r1)
clo = np.percentile(R_chg, 2.5, axis=0); chi = np.percentile(R_chg, 97.5, axis=0)
excl0 = (clo > 0) | (chi < 0)
top10 = np.argsort(r0)[:10]
out["bootstrap"] = dict(B=Bb, rank_ci_width_median=float(np.median(width)), rank_ci_width_top10=[float(x) for x in width[top10]],
                        rank_ci_top10=[[float(lo[i]), float(hi[i])] for i in top10],
                        n_agents_rankchg_ci_excludes0=int(excl0.sum()), n_agents_changed_obs=int((shift_obs != 0).sum()),
                        n_changed_and_ci_excl0=int(((shift_obs != 0) & excl0).sum()),
                        gain_ci_excl0=int(((np.percentile(G, 2.5, axis=0) > 0)).sum()),
                        obs_shift_within_own_rank_ci_halfwidth=int((np.abs(shift_obs) <= width / 2).sum()))
sig = [(str(names[i]), int(r0[i]), int(r1[i])) for i in np.where(excl0 & (shift_obs != 0))[0]]
out["bootstrap"]["agents_with_significant_shift"] = sig[:40]

# ---- (4) 이웃 순위 쌍의 구분 가능성
order = np.argsort(r0)
adj = []
for k in range(A - 1):
    i, j = order[k], order[k + 1]
    bb = int(((M[:, i] == 1) & (M[:, j] == 0)).sum()); cc = int(((M[:, i] == 0) & (M[:, j] == 1)).sum())
    pv = 1.0 if bb + cc == 0 else float(stats.binomtest(min(bb, cc), bb + cc, 0.5).pvalue)
    adj.append(pv)
adj = np.array(adj)
out["adjacent_pairs"] = dict(n_pairs=int(len(adj)), n_sig_p05=int((adj < 0.05).sum()), n_sig_bonf=int((adj < 0.05 / len(adj)).sum()),
                             top10_adjacent_p=[round(float(x), 3) for x in adj[:9]])
cnt = 0; tot = 0
for a_ in range(10):
    for b_ in range(a_ + 1, 10):
        i, j = order[a_], order[b_]
        bb = int(((M[:, i] == 1) & (M[:, j] == 0)).sum()); cc = int(((M[:, i] == 0) & (M[:, j] == 1)).sum())
        pv = 1.0 if bb + cc == 0 else float(stats.binomtest(min(bb, cc), bb + cc, 0.5).pvalue)
        tot += 1; cnt += pv < 0.05
out["top10_all_pairs_p05"] = dict(sig=int(cnt), total=tot)

# ---- (5) 에이전트별 불균등 의존
pm = M[mis].mean(0) * 100
out["agent_split"] = dict(mean_pass_on_mis=round(float(pm.mean()), 1), mean_pass_on_aligned=round(float(p_al.mean()), 1),
                          pearson_gain_vs_pass=round(float(stats.pearsonr(p_all, d)[0]), 3),
                          spearman_gain_vs_pass=round(float(stats.spearmanr(p_all, d)[0]), 3),
                          gain_for_top10=[round(float(d[i]), 2) for i in top10])
sp = np.sort(p_all)[::-1]
out["density"] = dict(n_agents_within_1pp_of_top=int((p_all >= sp[0] - 1).sum()), n_agents_within_2pp_of_top=int((p_all >= sp[0] - 2).sum()),
                      top_gap_1_10_pp=round(float(sp[0] - sp[9]), 2))

# ---- (7) 실패 중 불일치 문항에서 난 몫: "실패가 에이전트 잘못이 아닐 수 있는" 상한
def has(l, pats):
    return any(t.strip().split("-")[0] in pats for t in l.split(","))
sc_ul_is = np.array([has(l, {"SC", "UL", "IS"}) for l in lab])  # 문제 진술 밖을 요구하거나 명세가 부족한 쪽
dp_fp = np.array([has(l, {"DP", "FP"}) for l in lab])
fail = (1 - M).astype(bool)
nf = fail.sum(0)
share_mis = (fail & mis[:, None]).sum(0) / nf
share_sciuls = (fail & sc_ul_is[:, None]).sum(0) / nf
share_dpfp = (fail & dp_fp[:, None]).sum(0) / nf
out["failure_share"] = dict(
    n_sc_ul_is=int(sc_ul_is.sum()), n_dp_fp=int(dp_fp.sum()), n_dp_fp_only=int((dp_fp & ~sc_ul_is).sum()), n_mis=int(mis.sum()),
    item_share_mis_pct=round(100 * mis.mean(), 1), item_share_sc_ul_is_pct=round(100 * sc_ul_is.mean(), 1),
    mean_failure_share_mis_pct=round(float(100 * share_mis.mean()), 1), median_failure_share_mis_pct=round(float(100 * np.median(share_mis)), 1),
    mean_failure_share_sc_ul_is_pct=round(float(100 * share_sciuls.mean()), 1),
    top10_failure_share_mis_pct=[round(float(100 * share_mis[i]), 1) for i in top10],
    top10_failure_share_sc_ul_is_pct=[round(float(100 * share_sciuls[i]), 1) for i in top10],
    top10_mean_failure_share_mis_pct=round(float(100 * share_mis[top10].mean()), 1),
    top10_mean_failure_share_sc_ul_is_pct=round(float(100 * share_sciuls[top10].mean()), 1),
    top10_mean_failure_share_dp_fp_pct=round(float(100 * share_dpfp[top10].mean()), 1),
    never_resolved_in_sc_ul_is=int((nev & sc_ul_is).sum()), never_resolved_in_dp_fp=int((nev & dp_fp).sum()),
    mean_resolve_rate_sc_ul_is=round(float(100 * M[sc_ul_is].mean()), 1), mean_resolve_rate_dp_fp_only=round(float(100 * M[dp_fp & ~sc_ul_is].mean()), 1),
    mean_resolve_rate_aligned=round(float(100 * M[~mis].mean()), 1))
out["bootstrap"]["rank_ci_by_agent"] = [[int(r0[i]), float(lo[i]), float(hi[i]), int(r1[i])] for i in np.argsort(r0)]
json.dump(dict(random_n_changed=[int(x) for x in null[:, 0]], random_abs_shift=[round(float(x), 3) for x in null[:, 5]],
               matched_n_changed=[int(x) for x in nullm[:, 0]], matched_abs_shift=[round(float(x), 3) for x in nullm[:, 5]],
               obs_n_changed=int(obs[0]), obs_abs_shift=round(float(obs[5]), 3)), open(os.path.join(HERE, "leaderboard_null.json"), "w"))
json.dump(out, open(os.path.join(HERE, "leaderboard_results.json"), "w"), ensure_ascii=False, indent=1, default=str)
print("done")
