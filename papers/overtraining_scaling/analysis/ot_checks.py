"""Language models scale reliably with over-training (arXiv:2403.08540) 재계산. 학습·추론·표본 추출 없음.
실행: 이 폴더(analysis/)에서 `python3 ot_checks.py` (numpy, scipy, pandas). 결과는 ot_checks_results.json.
데이터: 저자 저장소(github.com/mlfoundations/scaling, MIT)의 exp_data를 ../data/에 받아 둔다(models/, evals/, eval_metadata.csv).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ot_lib import *  # noqa

R = {}
DS = ["c4_original", "rpj", "rw_original"]
META = load_meta()
df = load_all()
T46 = tasks46(df)
LOSS = "loss_c4_val"


def r4(x):
    return None if x is None else float(np.round(x, 6))


df["err17"] = avg_err(df, SUBSET17)
df["err46"] = avg_err(df, T46)

# ------------------------------------------------------------ A. 데이터 점검
R["A"] = {
    "n_models": int(len(df)),
    "per_dataset": df.dataset.value_counts().to_dict(),
    "seed_field_present": int(df.seed.notna().sum()),
    "seed_values": sorted(set(df.seed.dropna().tolist())),
    "n_tasks_in_evals": len(T46),
    "duplicates_per_cell": int(df.duplicated(["dataset", "model", "tok_mult"]).sum()),
    "N_values_B": sorted(set(np.round(df.N / 1e9, 3).tolist())),
    "M_values": sorted(df.tok_mult.unique().tolist()),
}
cells = df.groupby(["model", "dataset"]).tok_mult.apply(lambda s: sorted(s.tolist())).to_dict()
R["A"]["cells_M"] = {f"{k[0]}|{k[1]}": v for k, v in cells.items()}

# ------------------------------------------------------------ B. 식 (4) 적합: Table 6 재현, 식별성
FITS = {}
tab6 = {"c4_original": (141, 190, 0.121, 1.51), "rpj": (212, 367, 0.136, 1.84), "rw_original": (157, 246, 0.127, 1.73)}
RB = {}
for ds in DS:
    lp, ep = selected_points(df, ds)
    N, M, y = lp.N.values.astype(float), lp.tok_mult.values.astype(float), lp[LOSS].values
    p, allsol = fit_eq4_authors(N, M, y)
    pp = to_paper_params(p)
    pred = powlaw_ours(np.array([N, M]), *p)
    res = y - pred
    # 128개 시작점의 해: 최소 RMS와 가까운 서로 다른 해의 수
    sols = sorted(allsol, key=lambda t: t[0])
    best = sols[0][0]
    distinct = []
    for s, q in sols:
        if s < best * 1.0 + 1e-3:
            if not any(np.allclose(to_paper_params(q)["eta"], to_paper_params(d)["eta"], rtol=1e-2) and
                       np.allclose(q[3], d[3], rtol=1e-2) for d in distinct):
                distinct.append(q)
    # 야코비안, 조건수, 델타 방법 (자유도 1)
    def f(theta, N=N, M=M):
        return powlaw_ours(np.array([N, M]), *theta)
    J = numjac(f, p)
    sv = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
    sse = float(np.sum(res ** 2))
    dof = len(y) - 4
    s2 = sse / dof
    cov = s2 * np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(cov))
    tcrit = stats.t.ppf(0.975, dof)
    # 목표 예측과 델타 구간
    out = {}
    for name, tmodel, tm in [("1.4B_M640", "open_lm_1b", 640.0), ("6.9B_M20", "open_lm_7b", 20.0)]:
        row = df[(df.dataset == ds) & (df.model == tmodel) & (df.tok_mult == tm)]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        x = np.array([[r.N], [r.tok_mult]], dtype=float)
        pr = float(powlaw_ours(x, *p)[0])
        g = numjac(lambda th: powlaw_ours(x, *th), p)[0]
        sd = float(np.sqrt(g @ cov @ g))
        out[name] = {"gt": r4(r[LOSS]), "pred": r4(pr), "rel_err": r4(abs(pr - r[LOSS]) / r[LOSS]),
                     "delta_se": r4(sd), "delta_half95": r4(tcrit * sd),
                     "delta_half95_rel": r4(tcrit * sd / pr)}
    mstar = (pp["b"] / pp["a"]) ** (1 / (2 * pp["eta"]))
    RB[ds] = {"popt_authors_form": [r4(v) for v in p], "paper_form": {k: r4(v) for k, v in pp.items()},
              "table6": dict(zip(["a", "b", "eta", "E"], tab6[ds])),
              "rms_resid_dof1": r4((sse / dof) ** 0.5), "sse": float(sse), "n_pts": len(y), "dof": dof,
              "n_distinct_best_solutions": len(distinct), "n_starts": len(allsol),
              "cond_scaled_jacobian": r4(sv[0] / sv[-1]), "param_rel_se": [r4(a / abs(b)) for a, b in zip(se, p)],
              "targets": out, "M_star_eq10": r4(mstar),
              "compute_fit_flops": float(lp.C.sum()),
              "resid": [r4(v) for v in res]}
    FITS[ds] = p
R["B"] = RB
R["B_table6_M_star_paper"] = {"c4_original": 3.36, "rpj": 7.42, "rw_original": 5.85}

# ------------------------------------------------------------ B2. 식 (3)-(4) 유도 검산 (수치)
chk = []
for i in range(5):  # 고정된 임의 매개변수 5벌(대수 항등식 확인용, 표본 추출 아님)
    A, B, al, E = 60 + 90 * i, 400 - 60 * i, 0.15 + 0.05 * i, 1.0 + 0.2 * i
    N, M = 10 ** (7 + 0.5 * i), 10 ** (1 + 0.5 * i)
    D = M * N
    C = 6 * N * D
    eta = al / 2
    l3 = E + A * N ** (-al) + B * D ** (-al)
    l4 = E + (A * 6 ** eta * M ** eta + B * 6 ** eta * M ** (-eta)) * C ** (-eta)
    chk.append(abs(l3 - l4) / l3)
R["B2_eq3_eq4_max_rel_diff"] = float(max(chk))
# 계산 최적 M*: C 고정에서 a M^eta + b M^-eta 최소 -> (b/a)^(1/2 eta)
a_, b_, e_ = 141.0, 190.0, 0.121
Ms = np.logspace(-1, 3, 400001)
R["B2_Mstar_grid_vs_closed"] = [float(Ms[np.argmin(a_ * Ms ** e_ + b_ * Ms ** (-e_))]), float((b_ / a_) ** (1 / (2 * e_)))]

# ------------------------------------------------------------ C. 상대 오차 격자 (그림 5), 손실 예측
grid = {}
for ds in DS:
    p = FITS[ds]
    d = df[df.dataset == ds].copy()
    d["pred"] = powlaw_ours(np.array([d.N.values.astype(float), d.tok_mult.values.astype(float)]), *p)
    d["rel"] = np.abs(d.pred - d[LOSS]) / d[LOSS]
    grid[ds] = d
    lp, _ = selected_points(df, ds)
    d["is_fit"] = d.name.isin(lp.name)
rows = []
for ds in DS:
    d = grid[ds]
    for _, r in d.iterrows():
        rows.append({"dataset": ds, "N_B": NAME_N[r.model], "M": r.tok_mult, "rel_err": r4(r.rel), "is_fit": bool(r.is_fit),
                     "gt": r4(r[LOSS]), "pred": r4(r.pred), "C": float(r.C)})
R["C_grid"] = rows
allg = pd.concat([grid[d] for d in DS])
nf = allg[~allg.is_fit]
R["C_summary"] = {
    "n_nonfit": int(len(nf)), "n_fit": int(allg.is_fit.sum()),
    "median_rel_all_nonfit": r4(nf.rel.median()), "mean_rel_all_nonfit": r4(nf.rel.mean()), "max_rel_all_nonfit": r4(nf.rel.max()),
    "share_below_3pct": r4((nf.rel < 0.03).mean()), "share_below_1pct": r4((nf.rel < 0.01).mean()),
    "targets_N_ge_1p4B": {f"{r.dataset}|{NAME_N[r.model]}B|M{int(r.tok_mult)}": r4(r.rel) for _, r in nf[nf.N > 1e9].iterrows()},
    "median_rel_N_le_0.411B_nonfit": r4(nf[nf.N < 1e9].rel.median()),
    "median_rel_N_ge_1.4B": r4(nf[nf.N > 1e9].rel.median()),
    "M_lt20_median": r4(nf[nf.tok_mult < 20].rel.median()), "M_lt20_n": int((nf.tok_mult < 20).sum()),
    "M5_rel": {f"{r.dataset}|{NAME_N[r.model]}B": r4(r.rel) for _, r in nf[nf.tok_mult == 5].iterrows()},
}
# 같은 적합에서 부호: 예측이 실제보다 높은지(과대) 낮은지
nf = nf.assign(signed=(nf.pred - nf[LOSS]) / nf[LOSS])
R["C_summary"]["signed_N_ge_1.4B"] = {f"{r.dataset}|{NAME_N[r.model]}B|M{int(r.tok_mult)}": r4(r.signed) for _, r in nf[nf.N > 1e9].iterrows()}
R["C_summary"]["mean_signed_all_nonfit"] = r4(nf.signed.mean())

# 평가 집합 표본 오차: C4 eval 손실의 95% 구간 폭(상대)
ci = []
for _, r in df.iterrows():
    ci.append({"seq": (r.hi_seq_c4_val - r.lo_seq_c4_val) / 2 / r.loss_c4_val, "tok": (r.hi_tok_c4_val - r.lo_tok_c4_val) / 2 / r.loss_c4_val})
ci = pd.DataFrame(ci)
R["C_eval_noise"] = {"seq_halfwidth_rel_median": r4(ci.seq.median()), "seq_halfwidth_rel_max": r4(ci.seq.max()),
                     "tok_halfwidth_rel_median": r4(ci.tok.median()), "tok_halfwidth_rel_max": r4(ci.tok.max()),
                     "eval_tokens": 245760, "eval_sequences": 120}
# 목표 점의 구간 안에 예측이 들어가는지
inside = []
for ds in DS:
    d = grid[ds]
    for tmodel, tm in [("open_lm_1b", None), ("open_lm_7b", 20.0)]:
        sub = d[d.model == tmodel]
        for _, r in sub.iterrows():
            inside.append({"ds": ds, "model": tmodel, "M": r.tok_mult, "in_seq_ci": bool(r.lo_seq_c4_val <= r.pred <= r.hi_seq_c4_val),
                           "in_tok_ci": bool(r.lo_tok_c4_val <= r.pred <= r.hi_tok_c4_val)})
R["C_target_in_ci"] = inside

# ------------------------------------------------------------ D. 식 (5) 적합과 연쇄 예측
D = {}
for ds in DS:
    lp, ep = selected_points(df, ds)
    L = ep[LOSS].values
    for tag, col in [("17", "err17"), ("46", "err46")]:
        yv = ep[col].values
        (k, g, eps), cov = fit_eq5(L, yv)
        out = {"k": r4(k), "gamma": r4(g), "eps": r4(eps), "n_pts": len(L), "dof": len(L) - 3,
               "rms_resid": r4(np.sqrt(np.sum((yv - eq5(L, k, g, eps)) ** 2) / (len(L) - 3))),
               "param_rel_se": [r4(a / abs(b)) for a, b in zip(np.sqrt(np.diag(cov)), [k, g, eps])]}
        # 연쇄 예측
        p4 = FITS[ds]
        tg = {}
        for name, tmodel, tm in [("1.4B_Mmax", "open_lm_1b", "max"), ("6.9B_M20", "open_lm_7b", 20.0)]:
            sub = df[(df.dataset == ds) & (df.model == tmodel)]
            r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
            Lp = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *p4)[0])
            ep_ = float(eq5(Lp, k, g, eps))
            ep_true_loss = float(eq5(r[LOSS], k, g, eps))
            tg[name] = {"M": r.tok_mult, "gt_err": r4(r[col]), "pred_err_chain": r4(ep_),
                        "rel_chain": r4(abs(ep_ - r[col]) / r[col]), "abs_pp_chain": r4(100 * abs(ep_ - r[col])),
                        "rel_eq5_true_loss": r4(abs(ep_true_loss - r[col]) / r[col]),
                        "gt_loss": r4(r[LOSS]), "pred_loss": r4(Lp)}
        out["targets"] = tg
        # 1.4B M=20 제외한 적합 (표 7)
        lp_ = lp
        (k2, g2, e2), _ = fit_eq5(lp_[LOSS].values, lp_[col].values)
        tg2 = {}
        for name, tmodel, tm in [("1.4B_Mmax", "open_lm_1b", "max"), ("6.9B_M20", "open_lm_7b", 20.0)]:
            sub = df[(df.dataset == ds) & (df.model == tmodel)]
            r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
            Lp = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *p4)[0])
            ep_ = float(eq5(Lp, k2, g2, e2))
            tg2[name] = {"pred_err": r4(ep_), "rel": r4(abs(ep_ - r[col]) / r[col])}
        out["without_1.4B"] = {"params": [r4(k2), r4(g2), r4(e2)], "targets": tg2}
        D[f"{ds}|{tag}"] = out
R["D"] = D
# 과제별(개별) 6.9B 예측 오차: ARC-E, LAMBADA, OpenBookQA, HellaSwag (표 2)
indiv = {}
for ds in DS:
    lp, ep = selected_points(df, ds)
    r = df[(df.dataset == ds) & (df.model == "open_lm_7b")].iloc[0]
    Lp = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *FITS[ds])[0])
    o = {}
    for t, lab in [("arc_easy", "ARC-E"), ("lambada_openai", "LAMBADA"), ("openbook_qa", "OpenBookQA"), ("hellaswag_zeroshot", "HellaSwag_zs"), ("hellaswag", "HellaSwag_10shot")]:
        yv = 1 - ep["acc_" + t].values
        try:
            (k, g, eps), _ = fit_eq5(ep[LOSS].values, yv)
            pr = float(eq5(Lp, k, g, eps))
            o[lab] = r4(abs(pr - (1 - r["acc_" + t])) / (1 - r["acc_" + t]))
        except Exception as e:
            o[lab] = None
    indiv[ds] = o
R["D_individual_6.9B"] = indiv
R["D_table2_paper"] = {"c4_original": {"ARC-E": 0.2896, "LAMBADA": 0.1501, "OpenBookQA": 0.1680, "HellaSwag": 0.7958, "17": 0.0014},
                       "rpj": {"ARC-E": 0.0521, "LAMBADA": 0.1439, "OpenBookQA": 0.0844, "HellaSwag": 0.2573, "17": 0.0005},
                       "rw_original": {"ARC-E": 0.2606, "LAMBADA": 0.1655, "OpenBookQA": 0.0192, "HellaSwag": 0.8196, "17": 0.0294}}

# ------------------------------------------------------------ E. 하류 평균의 이항 표본 오차
meta_n = {}
for t in T46:
    meta_n[t] = int(META.loc[t, "#datapoints"]) if t in META.index else None
R["E_n_missing_meta"] = [t for t in T46 if meta_n[t] is None]
n17 = [meta_n[t] for t in SUBSET17]
R["E_n_per_task_17"] = dict(zip(SUBSET17, n17))
R["E_min_n_17"] = int(min(n17))


def se_avg(row, tasks):
    s = 0.0
    for t in tasks:
        p = 1 - row["acc_" + t]
        s += p * (1 - p) / meta_n[t]
    return np.sqrt(s) / len(tasks)


se_rows = {}
for ds in DS:
    for tmodel, tm in [("open_lm_1b", "max"), ("open_lm_7b", 20.0)]:
        sub = df[(df.dataset == ds) & (df.model == tmodel)]
        r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
        se = se_avg(r, SUBSET17)
        c = R["D"][f"{ds}|17"]["targets"]["1.4B_Mmax" if tmodel == "open_lm_1b" else "6.9B_M20"]
        se_rows[f"{ds}|{tmodel}"] = {"err17": r4(r.err17), "se_binom_unpaired": r4(se), "se_rel": r4(se / r.err17),
                                     "abs_diff_chain": r4(abs(c["pred_err_chain"] - c["gt_err"])),
                                     "diff_over_se": r4(abs(c["pred_err_chain"] - c["gt_err"]) / se)}
R["E_noise"] = se_rows
# 모든 모델의 SE 중앙값
R["E_se_median_all"] = r4(np.median([se_avg(r, SUBSET17) for _, r in df.iterrows()]))
R["E_se_median_46"] = r4(np.median([se_avg(r, T46) for _, r in df.iterrows()]))

# ------------------------------------------------------------ F. 17개 과제 선택 규칙
rb = {t: META.loc[t, "Random baseline"] / 100.0 for t in T46}
small = df[(df.model == "d=576_l=24_h=8")]
margin = {t: float((small["acc_" + t].max() - rb[t])) for t in T46}
sel = {t: (margin[t] >= 0.10) for t in T46}
R["F"] = {"n_small_models": int(len(small)), "margins_sorted": sorted([(round(v, 4), t) for t, v in margin.items()], reverse=True)[:25],
          "rule_selected": sorted([t for t in T46 if sel[t]]), "paper_list": sorted(SUBSET17),
          "in_rule_not_paper": sorted(set(t for t in T46 if sel[t]) - set(SUBSET17)),
          "in_paper_not_rule": sorted(set(SUBSET17) - set(t for t in T46 if sel[t]))}
R["F"]["margin_paper_list"] = {t: r4(margin[t]) for t in SUBSET17}
# 임계값 t 훑기 (그림 8 왼쪽): 6.9B 연쇄 예측 상대 오차
sweep = []
for thr in [-0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
    tasks = [t for t in T46 if margin[t] >= thr]
    if len(tasks) < 1:
        continue
    row = {"t_pp": round(thr * 100), "n_tasks": len(tasks)}
    for ds in DS:
        lp, ep = selected_points(df, ds)
        col = 1 - ep[["acc_" + t for t in tasks]].mean(axis=1)
        try:
            (k, g, eps), _ = fit_eq5(ep[LOSS].values, col.values)
            r = df[(df.dataset == ds) & (df.model == "open_lm_7b")].iloc[0]
            Lp = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *FITS[ds])[0])
            gt = 1 - np.mean([r["acc_" + t] for t in tasks])
            row[ds] = r4(abs(eq5(Lp, k, g, eps) - gt) / gt)
        except Exception:
            row[ds] = None
    sweep.append(row)
R["F_threshold_sweep_6.9B"] = sweep

# ------------------------------------------------------------ G. 적합 점 선택의 민감도 (결정적 열거)
sens = {}
for ds in DS:
    d = df[df.dataset == ds]
    base = d[(d.tok_mult == 20) & d.model.isin(FIT_MODELS)]
    cands = d[d.model.isin(FIT_MODELS) & (d.tok_mult != 20)]
    out = []
    for _, c in cands.iterrows():
        pts = pd.concat([base, c.to_frame().T])
        pts = pts.astype({"N": float, "tok_mult": float, LOSS: float})
        try:
            p, _ = fit_eq4_authors(pts.N.values, pts.tok_mult.values, pts[LOSS].values)
        except Exception:
            continue
        if p is None:
            continue
        rec = {"extra": f"{NAME_N[c.model]}B|M{int(c.tok_mult)}"}
        for name, tmodel, tm in [("1.4B_Mmax", "open_lm_1b", "max"), ("6.9B_M20", "open_lm_7b", 20.0)]:
            sub = d[d.model == tmodel]
            r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
            pr = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *p)[0])
            rec[name] = r4(abs(pr - r[LOSS]) / r[LOSS])
        out.append(rec)
    sens[ds] = out
R["G_extra_point_swap"] = sens
# M=20 만으로 적합하면 a,b 분리 불가: M 의존성 항 a M^eta + b M^-eta 의 M=20에서 한 값만 정해짐 -> M 외삽은 추가 점 하나에 의존
# 추가 적합: 작은 N(<=0.411B) 전체, M>=20 전부로 식 (4)
alls = {}
for ds in DS:
    d = df[df.dataset == ds]
    pts = d[d.model.isin(FIT_MODELS) & (d.tok_mult >= 20)]
    p, _ = fit_eq4_authors(pts.N.values.astype(float), pts.tok_mult.values.astype(float), pts[LOSS].values)
    rec = {"n_pts": int(len(pts)), "paper_form": {k: r4(v) for k, v in to_paper_params(p).items()}}
    for name, tmodel, tm in [("1.4B_Mmax", "open_lm_1b", "max"), ("6.9B_M20", "open_lm_7b", 20.0)]:
        sub = d[d.model == tmodel]
        r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
        pr = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *p)[0])
        rec[name] = r4(abs(pr - r[LOSS]) / r[LOSS])
    # 일반형 E + A N^-alpha + B D^-beta (alpha != beta)
    def f3(x, E, lA, al, lB, be):
        N, Dd = x
        return E + np.exp(lA) * N ** (-al) + np.exp(lB) * Dd ** (-be)
    best = None
    for al0 in [0.2, 0.34, 0.5]:
        for be0 in [0.2, 0.28, 0.5]:
            for E0 in [1.0, 1.7]:
                try:
                    q, _ = curve_fit(f3, (pts.N.values.astype(float), pts.D.values.astype(float)), pts[LOSS].values,
                                     p0=[E0, np.log(400 * 1e9 ** (al0 - 0.34)) if False else 5.0, al0, 5.0, be0], maxfev=20000)
                except Exception:
                    continue
                res = pts[LOSS].values - f3((pts.N.values.astype(float), pts.D.values.astype(float)), *q)
                s = float(np.sum(res ** 2))
                if best is None or s < best[0]:
                    best = (s, q)
    if best:
        q = best[1]
        g = {}
        for name, tmodel, tm in [("1.4B_Mmax", "open_lm_1b", "max"), ("6.9B_M20", "open_lm_7b", 20.0)]:
            sub = d[d.model == tmodel]
            r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
            pr = float(f3((np.array([r.N], dtype=float), np.array([r.D], dtype=float)), *q)[0])
            g[name] = r4(abs(pr - r[LOSS]) / r[LOSS])
        rec["free_alpha_beta"] = {"E": r4(q[0]), "alpha": r4(q[2]), "beta": r4(q[4]), "A": float(np.exp(q[1])), "B": float(np.exp(q[3])), "rel_err": g,
                                  "rms": r4(np.sqrt(best[0] / len(pts)))}
    alls[ds] = rec
R["G_all_small_points_fit"] = alls

# ------------------------------------------------------------ H. 계산량 산술
tg = {}
for ds in DS:
    d = df[df.dataset == ds]
    lp, ep = selected_points(df, ds)
    for name, tmodel, tm in [("1.4B_Mmax", "open_lm_1b", "max"), ("6.9B_M20", "open_lm_7b", 20.0)]:
        sub = d[d.model == tmodel]
        r = sub.sort_values("tok_mult").iloc[-1] if tm == "max" else sub[sub.tok_mult == tm].iloc[0]
        tg[f"{ds}|{name}"] = {"C": float(r.C), "D": float(r.D), "N": float(r.N), "ratio_vs_loss_fit": float(r.C / lp.C.sum()), "ratio_vs_err_fit": float(r.C / ep.C.sum()),
                              "C_over_max_fit_point": float(r.C / lp.C.max()), "M": float(r.tok_mult)}
R["H_compute"] = tg
R["H_fit_totals"] = {ds: {"loss_fit_C": float(selected_points(df, ds)[0].C.sum()), "err_fit_C": float(selected_points(df, ds)[1].C.sum())} for ds in DS}
ps = json.load(open(os.path.join(HERE, "table4_params.json"))) if os.path.exists(os.path.join(HERE, "table4_params.json")) else None
if ps:
    one_pass = sum(6 * 20 * (p * 1e9) ** 2 for p in ps)
    R["H_grid_search_est"] = {"n_arch": len(ps), "one_config_per_arch_flops": float(one_pass), "x435_over_130": float(one_pass * 435 / 130)}
# A100 시간 (표 3) 대 6ND
tab3 = {"0.011": (0.3, 10569312), "0.079": (5, 78914048), "0.154": (12, 153677376), "0.411": (75, 411616256), "1.4": (690, 1439795200), "6.9": (17000, 6889410560)}
R["H_table3_hours_vs_N2"] = {k: {"hours": v[0], "hours_per_N2": v[0] / (v[1] / 1e9) ** 2} for k, v in tab3.items()}

# ------------------------------------------------------------ I. 순위 상관 (부록 F: 0.88)
nine = []
for ds in DS:
    lp, ep = selected_points(df, ds)
    (k, g, eps), _ = fit_eq5(ep[LOSS].values, ep.err17.values)
    for _, r in df[(df.dataset == ds) & (df.N > 1e9)].iterrows():
        Lp = float(powlaw_ours(np.array([[r.N], [r.tok_mult]], dtype=float), *FITS[ds])[0])
        nine.append({"ds": ds, "N": NAME_N[r.model], "M": r.tok_mult, "gt_err": r.err17, "pred_err": float(eq5(Lp, k, g, eps)), "gt_loss": r[LOSS], "pred_loss": Lp})
nn = pd.DataFrame(nine)
R["I_rank"] = {"n": int(len(nn)), "spearman_pooled": r4(stats.spearmanr(nn.gt_err, nn.pred_err)[0]), "kendall_pooled": r4(stats.kendalltau(nn.gt_err, nn.pred_err)[0]),
               "spearman_loss": r4(stats.spearmanr(nn.gt_loss, nn.pred_loss)[0]),
               "rows": [{k: (r4(v) if isinstance(v, float) else v) for k, v in r.items()} for r in nine]}
# 같은 데이터셋 안에서만 (3개씩)
R["I_rank"]["within_dataset_pairs_correct"] = {}
for ds in DS:
    s = nn[nn.ds == ds]
    c = tot = 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            tot += 1
            c += int(np.sign(s.gt_err.iloc[i] - s.gt_err.iloc[j]) == np.sign(s.pred_err.iloc[i] - s.pred_err.iloc[j]))
    R["I_rank"]["within_dataset_pairs_correct"][ds] = [c, tot]

# ------------------------------------------------------------ J. 식 (5)의 점근값
rb17 = [rb[t] for t in SUBSET17]
rand_err17 = 1 - float(np.mean(rb17))
rb46 = [rb[t] for t in T46]
J = {"random_chance_avg_err_17": r4(rand_err17), "random_chance_avg_err_46": r4(1 - np.mean(rb46))}
for ds in DS:
    lp, ep = selected_points(df, ds)
    (k, g, eps), _ = fit_eq5(ep[LOSS].values, ep.err17.values)
    E_ = to_paper_params(FITS[ds])["E"]
    J[ds] = {"eps": r4(eps), "floor_at_E": r4(eps - k * np.exp(-g * E_)), "L_where_err_zero": r4(np.log(k / eps) / g),
             "err_at_vocab_uniform_L10.8": r4(eps - k * np.exp(-g * np.log(50000))),
             "min_err_obs": r4(df[df.dataset == ds].err17.min()), "max_err_obs": r4(df[df.dataset == ds].err17.max()),
             "loss_range_obs": [r4(df[df.dataset == ds][LOSS].min()), r4(df[df.dataset == ds][LOSS].max())],
             "loss_range_fit_pts": [r4(ep[LOSS].min()), r4(ep[LOSS].max())]}
R["J"] = J


# ------------------------------------------------------------ K. 오차 상쇄, 식 (5)의 M 의존성, 잔차 대 잡음
K = {"targets": {}, "eq5_resid_vs_M": {}}
for ds in DS:
    lp, ep = selected_points(df, ds)
    (k, g, eps), _ = fit_eq5(ep[LOSS].values, ep.err17.values)
    d = df[df.dataset == ds].copy()
    d["pred_true_loss"] = eq5(d[LOSS].values, k, g, eps)
    d["pred_loss"] = powlaw_ours(np.array([d.N.values.astype(float), d.tok_mult.values.astype(float)]), *FITS[ds])
    d["pred_chain"] = eq5(d.pred_loss.values, k, g, eps)
    d["resid5"] = d.err17 - d.pred_true_loss
    for _, r in d[d.N > 1e9].iterrows():
        K["targets"][f"{ds}|{NAME_N[r.model]}B|M{int(r.tok_mult)}"] = {
            "loss_signed": r4((r.pred_loss - r[LOSS]) / r[LOSS]), "eq5_true_loss_signed": r4((r.pred_true_loss - r.err17) / r.err17),
            "chain_signed": r4((r.pred_chain - r.err17) / r.err17), "in_fit_err": bool(r["name"] in set(ep.name))}
    nfit = d[~d.name.isin(ep.name)]
    sm = nfit[nfit.N < 1e9]
    K["eq5_resid_vs_M"][ds] = {
        "n_nonfit": int(len(nfit)),
        "mean_resid_M_le20": r4(sm[sm.tok_mult <= 20].resid5.mean()), "mean_resid_M_ge160": r4(sm[sm.tok_mult >= 160].resid5.mean()),
        "spearman_resid_logM": r4(stats.spearmanr(np.log(sm.tok_mult), sm.resid5)[0]),
        "rms_resid_all_nonfit": r4(np.sqrt((nfit.resid5 ** 2).mean())), "rms_resid_fit": r4(np.sqrt((d[d.name.isin(ep.name)].resid5 ** 2).mean())),
        "resid_1.4B_6.9B": {f"{NAME_N[r.model]}B|M{int(r.tok_mult)}": r4(r.resid5) for _, r in nfit[nfit.N > 1e9].iterrows()}}
    # 식 (5) 적합 점에서 하나 뺀 예측 (결정적 LOO, 자유도 2)
    loo = []
    for i in range(len(ep)):
        sub = ep.drop(ep.index[i])
        try:
            (k2, g2, e2), _ = fit_eq5(sub[LOSS].values, sub.err17.values)
            loo.append(r4(abs(eq5(ep[LOSS].values[i], k2, g2, e2) - ep.err17.values[i])))
        except Exception:
            loo.append(None)
    K["eq5_resid_vs_M"][ds]["loo_abs_err_fit_points"] = loo
R["K"] = K

# ------------------------------------------------------------ L. 계산 최적 M*(식 10)과 M=20의 손실 차이, 자유 α,β 적합의 M*(C)
Lb = {}
for ds in DS:
    pp = to_paper_params(FITS[ds])
    a_, b_, e_, E_ = pp["a"], pp["b"], pp["eta"], pp["E"]
    mstar = (b_ / a_) ** (1 / (2 * e_))
    out = {"M_star_5pt": r4(mstar)}
    for C in [1e20, 1e22]:
        f = lambda M: E_ + (a_ * M ** e_ + b_ * M ** (-e_)) * C ** (-e_)
        out[f"C={C:g}"] = {"L_at_Mstar": r4(f(mstar)), "L_at_M20": r4(f(20.0)), "rel_diff_M20_vs_Mstar": r4((f(20.0) - f(mstar)) / f(mstar)),
                          "L_at_M640": r4(f(640.0)), "reducible_ratio_M20_over_Mstar": r4((f(20.0) - E_) / (f(mstar) - E_))}
    g = R["G_all_small_points_fit"][ds]
    pa = g["paper_form"]
    out["M_star_all_small_eq4"] = r4((pa["b"] / pa["a"]) ** (1 / (2 * pa["eta"])))
    fr = g.get("free_alpha_beta")
    if fr:
        al, be, A, B = fr["alpha"], fr["beta"], fr["A"], fr["B"]
        Gc = (al * A / (be * B)) ** (1 / (al + be))
        aa = be / (al + be)
        ms = {}
        for C in [1e20, 1e22, 1e24]:
            Ns = Gc * (C / 6) ** aa
            ms[f"{C:g}"] = r4((C / 6) / Ns ** 2)
        out["M_star_free_alpha_beta_by_C"] = ms
    Lb[ds] = out
R["L"] = Lb

# ------------------------------------------------------------ M. 평행선 주장: M별 log(L-E) 대 log C 기울기 (N 4개, E는 5점 적합의 E)
Mb = {}
for ds in DS:
    E_ = to_paper_params(FITS[ds])["E"]
    eta_fit = to_paper_params(FITS[ds])["eta"]
    d = df[(df.dataset == ds) & df.model.isin(FIT_MODELS)]
    out = {}
    for mm in sorted(d.tok_mult.unique()):
        sub = d[d.tok_mult == mm].sort_values("C")
        if len(sub) < 3:
            continue
        sl = np.polyfit(np.log(sub.C.values.astype(float)), np.log(sub[LOSS].values.astype(float) - E_), 1)[0]
        out[str(int(mm))] = {"slope": r4(sl), "n": int(len(sub))}
    Mb[ds] = {"eta_fit": r4(eta_fit), "E": r4(E_), "slopes": out,
              "slope_range_M_ge20": [r4(min(v["slope"] for k_, v in out.items() if int(k_) >= 20)), r4(max(v["slope"] for k_, v in out.items() if int(k_) >= 20))]}
R["M_parallel"] = Mb

# ------------------------------------------------------------ N. 그림 5 인쇄 칸과 대조 (논문 그림 5를 눈으로 옮겨 적은 값, M = 10..640)
FIG5 = {
 "c4_original": {0.011: [1.1, 0.0, 0.2, 0.7, 0.9, 0.0, 0.6], 0.079: [2.6, 0.3, 0.2, 0.4, 0.1, 0.7, 0.8], 0.154: [1.5, 0.5, 1.1, 1.1, 3.3, 2.8, 0.6],
                 0.411: [0.5, 0.2, 0.0, 2.8, 0.2, 2.0, None], 1.4: {20: 0.8, 80: 1.5}, 6.9: {20: 4.3}},
 "rpj": {0.011: [0.3, 0.0, 0.3, 1.7, 1.1, 0.0, 1.0], 0.079: [2.2, 0.3, 0.2, 0.7, 1.4, 2.1, 2.3], 0.154: [0.8, 0.5, 0.6, 0.0, 0.4, 0.4, 0.3],
         0.411: [0.4, 0.2, 0.1, 0.3, 0.3, 1.4, 1.1], 1.4: {20: 0.1, 640: 0.7}, 6.9: {20: 0.7}},
 "rw_original": {0.011: [0.9, 0.0, 0.9, 1.9, 1.0, 0.0, 1.1], 0.079: [2.4, 0.1, 0.0, 0.5, 1.2, 2.0, 0.9], 0.154: [0.9, 0.2, 0.6, 2.8, 2.2, 0.8, 0.9],
                 0.411: [0.2, 0.1, 0.5, 0.8, 0.9, 0.9, 0.3], 1.4: {20: 0.6, 320: 0.0}, 6.9: {20: 1.6}},
}
Ms7 = [10, 20, 40, 80, 160, 320, 640]
gg = pd.DataFrame(R["C_grid"])
n_cells = n_match = 0
mism = []
for ds, tab in FIG5.items():
    for nb, vals in tab.items():
        items = list(zip(Ms7, vals)) if isinstance(vals, list) else list(vals.items())
        for m, v in items:
            if v is None:
                continue
            row = gg[(gg.dataset == ds) & (gg.N_B == nb) & (gg.M == m)]
            n_cells += 1
            ours = round(100 * row.rel_err.iloc[0], 1) if len(row) else None
            if ours is not None and abs(ours - v) < 0.051:
                n_match += 1
            else:
                mism.append([ds, nb, m, v, ours])
R["N_fig5_check"] = {"n_cells": n_cells, "n_match_1dp": n_match, "mismatches": mism}

# ------------------------------------------------------------ O. 다른 평가 집합(부록 F 그림 7, 10): 같은 5점 절차로 평가 집합별 식 (4) 적합
EV = {"id_paloma": {"c4_original": "loss_paloma_c4_en", "rpj": "loss_paloma_redpajama", "rw_original": "loss_paloma_falcon-refinedweb"},
      "ood_c4": {"prog": "loss_paloma_dolma_100_programing_languages", "ptb": "loss_paloma_ptb", "de": "loss_val_de-en_100"}}
O = {}


def grid_err(ds, key):
    lp, _ = selected_points(df, ds)
    p, _ = fit_eq4_authors(lp.N.values.astype(float), lp.tok_mult.values.astype(float), lp[key].values.astype(float))
    d = df[df.dataset == ds].copy()
    d["pred"] = powlaw_ours(np.array([d.N.values.astype(float), d.tok_mult.values.astype(float)]), *p)
    d["rel"] = np.abs(d.pred - d[key]) / d[key]
    d["is_fit"] = d.name.isin(lp.name)
    nf = d[(~d.is_fit) & (d.tok_mult >= 10)]
    return d, nf


for ds, key in EV["id_paloma"].items():
    d, nf = grid_err(ds, key)
    top = nf.sort_values("rel", ascending=False).head(3)
    O[f"id|{ds}"] = {"median": r4(nf.rel.median()), "max": r4(nf.rel.max()), "top3": [[NAME_N[r.model], r.tok_mult, r4(r.rel)] for _, r in top.iterrows()],
                     "targets": {f"{NAME_N[r.model]}B|M{int(r.tok_mult)}": r4(r.rel) for _, r in nf[nf.N > 1e9].iterrows()}}
for tag, key in EV["ood_c4"].items():
    d, nf = grid_err("c4_original", key)
    top = nf.sort_values("rel", ascending=False).head(3)
    O[f"ood|{tag}"] = {"median": r4(nf.rel.median()), "max": r4(nf.rel.max()), "top3": [[NAME_N[r.model], r.tok_mult, r4(r.rel)] for _, r in top.iterrows()],
                       "targets": {f"{NAME_N[r.model]}B|M{int(r.tok_mult)}": r4(r.rel) for _, r in nf[nf.N > 1e9].iterrows()}}
R["O_other_eval_sets"] = O

json.dump(R, open(os.path.join(HERE, "ot_checks_results.json"), "w"), indent=1, ensure_ascii=False, default=str)
print("done", len(json.dumps(R)))
