"""PDB 공개 결과 파일(문항별 점수)로 표 재계산, 군집 부트스트랩, 임계값·ε 민감도, 선택 편향 점검을 합니다.

입력: data/items.parquet (analysis/build_items.py가 만듦), data/results/task_ids/*.json
출력: analysis/pdb_results.json (모든 수치), 표준출력 요약
메모리 1 GB 미만, 수 분. 저장소 루트에서:
  OMP_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I precise_debugging/analysis/recompute_stats.py
"""
import json, os, itertools
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data")
OUT = {}
B = 4000
rng = np.random.default_rng(20261204)

NAME = {
    "claude-opus-4.7": "Claude-Opus-4.7", "gemini-3.1-pro-preview": "Gemini-3.1-Pro",
    "claude-sonnet-4-5-20250929": "Claude-Sonnet-4.5", "gemini-2.5-pro": "Gemini-2.5-Pro",
    "Qwen3-Coder-480B-A35B-Instruct-FP8": "Qwen3-Coder-480B", "qwen3.6-plus": "Qwen3.6-Plus",
    "kimi-k2.6": "Kimi-K2.6", "Kimi-K2-Instruct": "Kimi-K2-Instruct", "kimi-k2": "Kimi-K2-Instruct",
    "grok-code-fast-1": "Grok-Code-Fast", "Kimi-K2-Thinking": "Kimi-K2-Thinking", "kimi-k2-thinking": "Kimi-K2-Thinking",
    "deepseek-chat": "DeepSeek-V3.2", "deepseek-reasoner": "DeepSeek-V3.2-Thinking",
    "gpt-5.1-codex": "GPT-5.1-Codex", "gpt-5.5": "GPT-5.5",
}

df = pd.read_parquet(os.path.join(D, "items.parquet"))
df["model"] = df["model"].map(NAME)
df["key"] = df["bench"] + "|" + df["task_id"]
df["pass_over"] = None


def boot_weights(n_cl):
    return rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=B).astype(np.float32)


def pivot(sub, col):
    return sub.pivot(index="key", columns="model", values=col)


def cluster_index(keys, cl_map):
    cl = np.array([cl_map[k] for k in keys])
    uniq, inv = np.unique(cl, return_inverse=True)
    return inv, len(uniq)


def cl_sums(M, inv, ncl):
    """M [n_items, m] -> [ncl, m] 군집별 합, 군집 크기"""
    S = np.zeros((ncl, M.shape[1]))
    np.add.at(S, inv, M)
    N = np.bincount(inv, minlength=ncl).astype(float)
    return S, N


def boot_means(S, N, W):
    return (W @ S) / (W @ N)[:, None]


def ci(x, q=(2.5, 97.5)):
    return [float(np.percentile(x, q[0])), float(np.percentile(x, q[1]))]


def pval(d):
    lo = (np.sum(d <= 0) + 1) / (len(d) + 1)
    hi = (np.sum(d >= 0) + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------- 집합 구성 ----------------
ids = set(json.load(open(os.path.join(D, "results/task_ids/pdb_single_bigcodebench.json")))) | \
      set(json.load(open(os.path.join(D, "results/task_ids/pdb_single_livecodebench.json"))))
full = df[df["set"] == "single_full"].copy()
single_old = full[full["task_id"].isin(ids)]
hard = df[df["set"] == "single_hard"]
single = pd.concat([single_old, hard])
OUT["n_single"] = int(single["key"].nunique())
OUT["n_full"] = int(full["key"].nunique())

# 1) 쉬운 문항 제거 기준 재현: 9모델 중 7 이상이 (정밀도=재현율=1, 단위=1)
full["perfect"] = ((full["prec"] >= 1 - 1e-12) & (full["rec"] >= 1 - 1e-12) & (full["unit"] == 1)).astype(int)
pc = full.groupby("key")["perfect"].sum()
easy_keys = set(pc[pc >= 7].index)
single_keys = set(single["key"])
OUT["easy_filter"] = {"removed_by_rule": len(easy_keys), "full_minus_single": OUT["n_full"] - OUT["n_single"],
                      "rule_equals_released_filter": easy_keys == (set(full["key"]) - single_keys)}

cl_map = dict(zip(df["key"], df["cluster"]))

# ---------------- 2) 모델 표와 군집 부트스트랩 ----------------
def model_table(sub, label):
    P = pivot(sub, "prec"); R = pivot(sub, "rec"); U = pivot(sub, "unit")
    keys = P.index.tolist()
    inv, ncl = cluster_index(keys, cl_map)
    models = P.columns.tolist()
    M = np.hstack([P.values, R.values, U.values.astype(float)])
    S, N = cl_sums(M, inv, ncl)
    W = boot_weights(ncl)
    bm = boot_means(S, N, W)
    m = len(models)
    res = {}
    n = len(keys)
    for j, mod in enumerate(models):
        row = {"n": n, "n_clusters": int(ncl)}
        for t, nm in enumerate(["prec", "rec", "unit"]):
            col = M[:, t * m + j]
            mean = col.mean()
            se_iid = col.std(ddof=1) / np.sqrt(n)
            lo, hi = ci(bm[:, t * m + j])
            row[nm] = {"mean": float(mean * 100), "iid_half": float(1.96 * se_iid * 100),
                       "cl_lo": lo * 100, "cl_hi": hi * 100, "cl_half": (hi - lo) / 2 * 100}
        res[mod] = row
    return res, (P, R, U, keys, inv, ncl, models, M, S, N, W, bm)


tab_single, ctx_single = model_table(single, "single")
OUT["table_single"] = tab_single
tab_full, ctx_full = model_table(full, "full")
OUT["table_full"] = tab_full
wild_bc = df[df["set"] == "wild"]
tab_wild_bc, ctx_wild_bc = model_table(wild_bc, "wild_bc")
OUT["table_wild_bcblcb"] = tab_wild_bc
wild_swe = df[df["set"] == "wild_swe"]
tab_wild_swe, ctx_wild_swe = model_table(wild_swe, "wild_swe")
OUT["table_wild_swe"] = tab_wild_swe
# PDB-Wild(484)는 SWE 8모델 x BCB/LCB 같은 8모델만 합집합
wild_all = pd.concat([wild_bc, wild_swe])
eight = set(wild_swe["model"].unique())
tab_wild, ctx_wild = model_table(wild_all[wild_all["model"].isin(eight)], "wild")
OUT["table_wild_484"] = tab_wild

# 군집 설계 효과: 군집 CI 반폭 / iid 반폭
def deff(tab):
    r = []
    for mod, v in tab.items():
        for nm in ("prec", "rec", "unit"):
            r.append(v[nm]["cl_half"] / v[nm]["iid_half"])
    return [float(np.min(r)), float(np.median(r)), float(np.max(r))]
OUT["cluster_ci_ratio_single"] = deff(tab_single)
OUT["cluster_ci_ratio_wild"] = deff(tab_wild)
OUT["n_clusters_single"] = int(ctx_single[5])


def pair_delta(ctx, a, b, metric):
    """모델 a - b, 군집 부트스트랩 (metric: 0 prec, 1 rec, 2 unit)"""
    P, R, U, keys, inv, ncl, models, M, S, N, W, bm = ctx
    m = len(models)
    ia, ib = models.index(a), models.index(b)
    d = bm[:, metric * m + ia] - bm[:, metric * m + ib]
    point = M[:, metric * m + ia].mean() - M[:, metric * m + ib].mean()
    return float(point * 100), [x * 100 for x in ci(d)], pval(d), d


# ---------------- 3) 순위 역전: 단위 대 정밀도 ----------------
def rank_inversions(ctx, tag):
    P, R, U, keys, inv, ncl, models, M, S, N, W, bm = ctx
    m = len(models)
    pm = M[:, :m].mean(0); um = M[:, 2 * m:3 * m].mean(0)
    from scipy.stats import spearmanr, kendalltau
    rho = spearmanr(um, pm).correlation
    rhos = np.array([spearmanr(bm[b, 2 * m:3 * m], bm[b, :m]).correlation for b in range(0, B, 4)])
    res = {"spearman_unit_vs_prec": float(rho), "spearman_ci": ci(rhos)}
    pairs = list(itertools.combinations(range(m), 2))
    dp, du, pp, pu = [], [], [], []
    for i, j in pairs:
        d1 = bm[:, i] - bm[:, j]
        d2 = bm[:, 2 * m + i] - bm[:, 2 * m + j]
        dp.append(pm[i] - pm[j]); du.append(um[i] - um[j])
        pp.append(pval(d1)); pu.append(pval(d2))
    hp, hu = holm(pp), holm(pu)
    inv_pairs = []
    for k, (i, j) in enumerate(pairs):
        if hp[k] < 0.05 and hu[k] < 0.05 and dp[k] * du[k] < 0:
            inv_pairs.append([models[i], models[j], float(dp[k] * 100), float(du[k] * 100)])
    res["n_pairs"] = len(pairs)
    res["n_prec_sig"] = int((hp < 0.05).sum()); res["n_unit_sig"] = int((hu < 0.05).sum())
    res["n_significant_reversals"] = len(inv_pairs)
    res["reversals"] = inv_pairs
    # 정밀도 순위 동률 구분 가능한 쌍 비율
    res["prec_pairs_not_sig"] = [[models[i], models[j]] for k, (i, j) in enumerate(pairs) if hp[k] >= 0.05]
    return res

OUT["rank_inversion_single"] = rank_inversions(ctx_single, "single")
OUT["rank_inversion_full9"] = rank_inversions(ctx_full, "full")
OUT["rank_inversion_wild"] = rank_inversions(ctx_wild, "wild")

# ---------------- 4) 가족 안 비교: 최신 모델일수록 과하게 고치는가 ----------------
fam = [
    ("Claude", "Claude-Opus-4.7", "Claude-Sonnet-4.5", ctx_single, "Single"),
    ("Gemini", "Gemini-3.1-Pro", "Gemini-2.5-Pro", ctx_single, "Single"),
    ("Kimi(Instruct 대비)", "Kimi-K2.6", "Kimi-K2-Instruct", ctx_single, "Single"),
    ("Kimi(Thinking 대비)", "Kimi-K2.6", "Kimi-K2-Thinking", ctx_single, "Single"),
    ("Qwen", "Qwen3.6-Plus", "Qwen3-Coder-480B", ctx_single, "Single"),
    ("추론 모드 DeepSeek", "DeepSeek-V3.2-Thinking", "DeepSeek-V3.2", ctx_full, "Full9"),
    ("추론 모드 Kimi", "Kimi-K2-Thinking", "Kimi-K2-Instruct", ctx_full, "Full9"),
    ("Claude(Wild)", "Claude-Opus-4.7", "Claude-Sonnet-4.5", ctx_wild, "Wild484"),
    ("Gemini(Wild)", "Gemini-3.1-Pro", "Gemini-2.5-Pro", ctx_wild, "Wild484"),
    ("GPT(Wild)", "GPT-5.5", "GPT-5.1-Codex", ctx_wild, "Wild484"),
    ("Kimi(Wild)", "Kimi-K2.6", "Gemini-2.5-Pro", ctx_wild, "Wild484"),
]
fam = fam[:-1]  # 마지막 줄은 가족 비교가 아님
rows = []
ps = []
for name, a, b, ctx, st in fam:
    r = {"family": name, "newer_or_mode": a, "older_or_base": b, "set": st}
    for mi, mn in enumerate(["prec", "rec", "unit"]):
        pt, c, p, _ = pair_delta(ctx, a, b, mi)
        r[mn] = {"delta": pt, "ci": c, "p": p}
    ps.append(r["prec"]["p"])
    rows.append(r)
adj = holm(ps)
for r, a in zip(rows, adj):
    r["prec"]["p_holm"] = float(a)
OUT["family_pairs"] = rows

# ---------------- 5) 통과했지만 과하게 고침: 임계값 민감도 ----------------
P, R, U, keys, inv, ncl, models, M, S, N, W, bm = ctx_single
m = len(models)
sing = single.copy()
def share_pass_lt(sub, tau):
    g = sub[sub["unit"] == 1]
    return (g["prec"] < tau).mean()
thr = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
sens = {}
for mod in models:
    sub = sing[sing["model"] == mod]
    g = sub[sub["unit"] == 1]
    sens[mod] = {"pass_rate": float(sub["unit"].mean()),
                 **{f"pass&prec<{t}": float((g["prec"] < t).mean()) for t in thr},
                 "all&pass&prec<0.5": float(((sub["unit"] == 1) & (sub["prec"] < 0.5)).mean()),
                 "median_n_pred": float(sub["n_pred"].median()),
                 "k1_n_pred_ge10": float((sub[sub["bug_count"] == 1]["n_pred"] >= 10).mean()),
                 "k1_pass_n_pred_ge10": float((sub[(sub["bug_count"] == 1) & (sub["unit"] == 1)]["n_pred"] >= 10).mean()),
                 "mean_prec": float(sub["prec"].mean()),
                 "mean_prec_e0": float(sub["prec_e0"].mean()), "mean_prec_e1": float(sub["prec_e1"].mean()),
                 "mean_prec_e2": float(sub["prec_e2"].mean())}
OUT["threshold_sensitivity"] = sens
from scipy.stats import kendalltau, spearmanr
def rank_vec(key):
    return [sens[mo][key] for mo in models]
keys_t = [f"pass&prec<{t}" for t in thr[:-1]]
tau_mat = {}
for k1 in keys_t + ["mean_prec_e0", "mean_prec_e1", "mean_prec_e2"]:
    for k2 in keys_t + ["mean_prec_e0", "mean_prec_e1", "mean_prec_e2"]:
        if k1 < k2:
            a = rank_vec(k1); b = rank_vec(k2)
            tau_mat[f"{k1}|{k2}"] = float(kendalltau(a, b).correlation)
OUT["threshold_rank_kendall"] = tau_mat
# 정밀도 ε별 모델 순위 (ε=0,1,2) 와 순위 변화
eps_rank = {}
for e in (0, 1, 2):
    eps_rank[f"e{e}"] = {mo: float(sing[sing["model"] == mo][f"prec_e{e}"].mean() * 100) for mo in models}
OUT["eps_precision_single"] = eps_rank
OUT["eps_kendall"] = {"e0_vs_e2": float(kendalltau([eps_rank["e0"][x] for x in models], [eps_rank["e2"][x] for x in models]).correlation),
                      "e1_vs_e2": float(kendalltau([eps_rank["e1"][x] for x in models], [eps_rank["e2"][x] for x in models]).correlation)}
# 임계값 변경 시 "통과 시 정밀도 < 0.5" 비율의 군집 CI (대표: 0.5)
def boot_pass_share(sub_all, tau):
    pass_n = {}
    out = {}
    for mod in models:
        s = sub_all[sub_all["model"] == mod].set_index("key")
        s = s.loc[keys]
        a = ((s["unit"] == 1) & (s["prec"] < tau)).values.astype(float)
        b = (s["unit"] == 1).values.astype(float)
        Sm, Nm = cl_sums(np.column_stack([a, b]), inv, ncl)
        sa, sb = W @ Sm[:, 0], W @ Sm[:, 1]
        r = sa / sb
        out[mod] = {"point": float(a.sum() / b.sum()), "ci": ci(r)}
    return out
OUT["pass_prec_lt_0.5_ci"] = boot_pass_share(sing, 0.5)
OUT["pass_prec_lt_0.25_ci"] = boot_pass_share(sing, 0.25)

# ---------------- 6) 정밀도·재현율·통과의 관계 ----------------
rel = {}
sf = full[full["task_id"].isin(ids)] if False else None
# (a) 버그 수 k별 평균 (Single, 9 구모델 평균/13모델 평균)
byk = sing.groupby(["bug_count"])[["prec", "rec", "unit"]].mean()
OUT["by_bug_count_single_all13"] = {int(k): {c: float(v * 100) for c, v in row.items()} for k, row in byk.iterrows()}
old9 = set(single_old["model"].unique())
byk9 = sing[sing["model"].isin(old9)].groupby(["bench", "bug_count"])[["prec", "rec", "unit"]].mean()
OUT["by_bug_count_single_old9_by_bench"] = {f"{a}|{b}": {c: float(v * 100) for c, v in row.items()} for (a, b), row in byk9.iterrows()}
# 모델별 k 추세 방향 (정밀도와 통과율이 k에 따라 같은 방향인지)
dirs = {}
for mod in models:
    s = sing[sing["model"] == mod].groupby("bug_count")[["prec", "unit", "rec"]].mean()
    dirs[mod] = {"prec_k1_to_k4": float((s.loc[4, "prec"] - s.loc[1, "prec"]) * 100),
                 "unit_k1_to_k4": float((s.loc[4, "unit"] - s.loc[1, "unit"]) * 100),
                 "rec_k1_to_k4": float((s.loc[4, "rec"] - s.loc[1, "rec"]) * 100)}
OUT["k_trend_by_model"] = dirs
# (b) 통과한 패치의 구성, 실패한 패치의 구성 (13모델 풀링, 모델별도)
def comp(sub):
    p = sub[sub["unit"] == 1]; f = sub[sub["unit"] == 0]
    r = {"n_pass": int(len(p)), "n_fail": int(len(f))}
    r["pass_rec1_prec1"] = float(((p["rec"] >= 1 - 1e-12) & (p["prec"] >= 1 - 1e-12)).mean())
    r["pass_rec1_prec_lt1"] = float(((p["rec"] >= 1 - 1e-12) & (p["prec"] < 1 - 1e-12)).mean())
    r["pass_rec_lt1"] = float((p["rec"] < 1 - 1e-12).mean())
    r["pass_rec0"] = float((p["rec"] == 0).mean())
    r["pass_rec_lt1_npred_le3"] = float(((p["rec"] < 1 - 1e-12) & (p["n_pred"] <= 3)).mean())
    r["pass_rec_lt1_unmatched_pred_only"] = float(((p["rec"] < 1 - 1e-12) & (p["n_p2"] == 0)).mean())
    r["fail_rec1"] = float((f["rec"] >= 1 - 1e-12).mean())
    r["fail_rec_lt1_prec1"] = float(((f["rec"] < 1 - 1e-12) & (f["prec"] >= 1 - 1e-12)).mean())
    r["fail_rec_lt1_prec_lt1"] = float(((f["rec"] < 1 - 1e-12) & (f["prec"] < 1 - 1e-12)).mean())
    r["corr_prec_unit_item"] = float(np.corrcoef(sub["prec"], sub["unit"])[0, 1])
    r["corr_rec_unit_item"] = float(np.corrcoef(sub["rec"], sub["unit"])[0, 1])
    r["corr_prec_rec_item"] = float(np.corrcoef(sub["prec"], sub["rec"])[0, 1])
    return r
OUT["composition_pooled_single"] = comp(sing)
OUT["composition_by_model_single"] = {mod: comp(sing[sing["model"] == mod]) for mod in models}
# (c) 단위 - 재현율 격차 (통과했지만 GT 버그와 짝지어지지 않음)
gap = {}
for mod in models:
    j = models.index(mod)
    pt = (M[:, 2 * m + j] - M[:, m + j]).mean() * 100
    d = (bm[:, 2 * m + j] - bm[:, m + j]) * 100
    gap[mod] = {"unit_minus_recall": float(pt), "ci": ci(d)}
OUT["unit_minus_recall"] = gap

# ---------------- 7) 선택 편향(쉬운 문항 제거) ----------------
fp = full.pivot(index="key", columns="model", values="perfect")
loo = {}
for mod in fp.columns:
    others = fp.drop(columns=[mod]).sum(axis=1)
    remove = others >= 7  # 다른 8모델 중 7 이상이 완벽: 자기 결과를 쓰지 않는 제거 기준
    sub = full[(full["model"] == mod) & (~full["key"].isin(remove[remove].index))]
    remove6 = others >= 6  # 더 강한 제거: 자기 결과를 쓰지 않고 다른 8모델 중 6 이상 완벽이면 제거
    sub6 = full[(full["model"] == mod) & (~full["key"].isin(remove6[remove6].index))]
    border = int(((others == 6)).sum())
    sub_actual = full[(full["model"] == mod) & (full["key"].isin(single_keys))]
    sub_all = full[full["model"] == mod]
    loo[mod] = {"n_loo": int(len(sub)), "n_loo6": int(len(sub6)), "n_border_others6": border,
                "prec_loo6": float(sub6["prec"].mean() * 100), "unit_loo6": float(sub6["unit"].mean() * 100), "prec_loo": float(sub["prec"].mean() * 100),
                "unit_loo": float(sub["unit"].mean() * 100), "rec_loo": float(sub["rec"].mean() * 100),
                "prec_actual_single": float(sub_actual["prec"].mean() * 100),
                "unit_actual_single": float(sub_actual["unit"].mean() * 100),
                "rec_actual_single": float(sub_actual["rec"].mean() * 100),
                "prec_full": float(sub_all["prec"].mean() * 100), "unit_full": float(sub_all["unit"].mean() * 100)}
OUT["selection_loo"] = loo
# 새 4모델 vs Sonnet/Gemini 2.5: 같은 문항(Single) 비교와 LOO 필터 하에서의 구모델 점수 차
OUT["easy_removed_items_old_model_perfect_share"] = float(full[full["key"].isin(easy_keys)]["perfect"].mean())
OUT["single_items_old_model_perfect_share"] = float(full[full["key"].isin(single_keys)]["perfect"].mean())

# ---------------- 8) 버그 생성 모델, 자기 생성 효과 ----------------
gm = {}
sing_m = sing.copy()
for g, sub in sing_m.groupby("source_model"):
    gm[g] = {"n_items": int(sub["key"].nunique()),
             "prec": float(sub["prec"].mean() * 100), "rec": float(sub["rec"].mean() * 100), "unit": float(sub["unit"].mean() * 100)}
OUT["generator_means_single_all_models"] = gm
# 구성 교란: 생성기별 BCB/LCB 비율과 평균 버그 수
conf = sing_m[sing_m["model"] == "Claude-Sonnet-4.5"].groupby("source_model").agg(
    n=("key", "count"), bcb=("bench", lambda x: (x == "bigcodebench").mean()), k=("bug_count", "mean"), gt_len=("gt_length", "mean"))
OUT["generator_composition"] = conf.round(3).to_dict(orient="index")
# 자기 생성 효과: 같은 문항에서 생성기 g가 만든 버그를 디버거 d가 풀 때, d==g 여부
gen_map = {"claude-sonnet-4.5": "Claude-Sonnet-4.5", "gemini-2.5-pro": "Gemini-2.5-Pro", "gpt-5.1-codex": "GPT-5.1-Codex"}
Pm = P; keys_idx = pd.Index(keys)
srcmodel = single.drop_duplicates("key").set_index("key").loc[keys, "source_model"].map(gen_map)
self_eff = {}
for d_name in ["Claude-Sonnet-4.5", "Gemini-2.5-Pro", "GPT-5.1-Codex"]:
    own = (srcmodel == d_name).values
    res = {}
    for nm, MM in [("prec", P), ("unit", U), ("rec", R)]:
        arr = MM.values.astype(float)
        j = models.index(d_name)
        others = [x for x in models if x != d_name]
        oi = [models.index(x) for x in others]
        # 차이의 차이: (d의 own - d의 non-own) - (타모델 평균 own - 타모델 평균 non-own)
        y = arr[:, j] - arr[:, oi].mean(1)
        Sy, Ny = cl_sums(np.column_stack([y * own, own.astype(float), y * (~own), (~own).astype(float)]), inv, ncl)
        num_o = (W @ Sy[:, 0]) / (W @ Sy[:, 1]); num_n = (W @ Sy[:, 2]) / (W @ Sy[:, 3])
        dd = (num_o - num_n) * 100
        pt = (y[own].mean() - y[~own].mean()) * 100
        res[nm] = {"did": float(pt), "ci": ci(dd), "p": pval(dd), "n_own": int(own.sum())}
    self_eff[d_name] = res
OUT["self_generation_did"] = self_eff

# ---------------- 9) 결함 유형별 재현율 (k=1) ----------------
k1 = single[single["bug_count"] == 1]
bt = k1.groupby(["model", "bug_type"])["rec"].mean().unstack() * 100
OUT["recall_by_bug_type_k1"] = bt.round(1).to_dict(orient="index")
OUT["bug_type_counts_k1"] = k1[k1["model"] == "Claude-Sonnet-4.5"]["bug_type"].value_counts().to_dict()

# ---------------- 10) Wild와 SWE-smith, Kimi-K2.6 무응답 ----------------
nk = wild_swe[(wild_swe["model"] == "Kimi-K2.6")]
OUT["kimi_k26_swe_no_output"] = {"n": int(len(nk)), "no_output": int(nk["no_output"].fillna(False).sum()),
                                  "prec_all": float(nk["prec"].mean() * 100), "unit_all": float(nk["unit"].mean() * 100),
                                  "prec_answered": float(nk[nk["no_output"].fillna(False) != True]["prec"].mean() * 100),
                                  "unit_answered": float(nk[nk["no_output"].fillna(False) != True]["unit"].mean() * 100)}
# Kimi-K2.6 Single: 통과 0이지만 재현율 높음
kk = sing[sing["model"] == "Kimi-K2.6"]
OUT["kimi_k26_single"] = {"unit": float(kk["unit"].mean()), "rec": float(kk["rec"].mean()),
                          "fail_rec1_share_of_fail": float(((kk["unit"] == 0) & (kk["rec"] >= 1 - 1e-12)).sum() / (kk["unit"] == 0).sum()),
                          "n_pred_zero_share": float((kk["n_pred"] == 0).mean())}
for mod in ["Claude-Opus-4.7", "Gemini-3.1-Pro", "GPT-5.5", "GPT-5.1-Codex"]:
    pass
# Wild 중요 쌍
wp = []
for a, b in [("Claude-Opus-4.7", "GPT-5.5"), ("Gemini-3.1-Pro", "GPT-5.5"), ("Claude-Opus-4.7", "Gemini-3.1-Pro"), ("GPT-5.5", "GPT-5.1-Codex")]:
    r = {"a": a, "b": b}
    for mi, mn in enumerate(["prec", "rec", "unit"]):
        pt, c, p, _ = pair_delta(ctx_wild, a, b, mi)
        r[mn] = {"delta": pt, "ci": c, "p": p}
    wp.append(r)
OUT["wild_pairs"] = wp
# Single 핵심 쌍: Qwen3-Coder 대 GPT-5.1-Codex, DeepSeek-Thinking
sp = []
for a, b in [("Qwen3-Coder-480B", "GPT-5.1-Codex"), ("Qwen3-Coder-480B", "DeepSeek-V3.2-Thinking"), ("Claude-Sonnet-4.5", "Gemini-2.5-Pro"),
             ("Claude-Opus-4.7", "Gemini-3.1-Pro"), ("GPT-5.1-Codex", "DeepSeek-V3.2-Thinking")]:
    r = {"a": a, "b": b}
    for mi, mn in enumerate(["prec", "rec", "unit"]):
        pt, c, p, _ = pair_delta(ctx_single, a, b, mi)
        r[mn] = {"delta": pt, "ci": c, "p": p}
    sp.append(r)
OUT["single_pairs"] = sp

json.dump(OUT, open(os.path.join(ROOT, "analysis", "pdb_results.json"), "w"), indent=1, ensure_ascii=False)
print("done", OUT["easy_filter"], OUT["n_single"], OUT["n_full"], OUT["n_clusters_single"])
