"""ECHO 표의 차이가 표본 오차 위인가. 과제별 결과가 공개되어 있지 않아 쌍체 검정은 할 수 없고 경계를 계산한다.
(a) 시행을 독립으로 본 Fisher 정확 검정(가장 낙관적), (b) 과제 군집 설계 효과(DEFF) 민감도, (c) 논문 부록 B의 자체 오차(TB2 pass@1 SE 약 1.5 pp),
(d) pass@1, pass@3, pass@5 에서 복원한 과제별 성공 횟수 분포로 한 군집 부트스트랩(짝 없음 / 순위 짝지음 = 최대 양의 상관 경계).
Holm 은 TB2 pass@1 세 쌍(3개 시작 정책)과 내부 평가 9칸에 따로 적용한다.
실행: python3 -I significance_check.py -> significance_check_results.json
"""
import itertools
import json
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_data import COLS, EVAL, FIG5, TABLE1, TABLE3, TABLE4

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(20261206)
res = {}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def fisher(k1, n1, k2, n2):
    return stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def z_p(p1, n1, p2, n2, deff=1.0):
    pp = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2) * deff)
    z = (p2 - p1) / se
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 2), round(100 * (c + h), 2)


# ---------- (a)+(b)+(c) TB2 pass@1 ----------
tasks, att = EVAL["TB2"]
N = tasks * att
tb2 = {}
pairs = [("Qwen3-8B", "GRPO", "ECHO"), ("OT-SFT", "GRPO", "ECHO"), ("Qwen3-14B", "GRPO", "ECHO"), ("Qwen3-8B", "Base", "GRPO"), ("Qwen3-14B", "Base", "GRPO"), ("Qwen3-8B", "GRPO", "SFTGRPO")]
for m, a, b in pairs:
    if b == "SFTGRPO":
        va, vb = TABLE1["Qwen3-8B"]["GRPO"], TABLE1["OT-SFT"]["GRPO"]
    else:
        va, vb = TABLE1[m][a], TABLE1[m][b]
    k1, k2 = round(va[3] / 100 * N), round(vb[3] / 100 * N)
    f = fisher(k1, N, k2, N)
    row = {"k_a": k1, "k_b": k2, "diff_pp": round(vb[3] - va[3], 2), "wilson_a": wilson(k1, N), "wilson_b": wilson(k2, N), "fisher_trial_level_p": f}
    for d in (1, 2, 4, 8):
        row[f"z_p_deff{d}"] = round(z_p(k1 / N, N, k2 / N, N, d)[1], 4)
    # 논문 자체 SE 1.5 pp (부록 B)
    se = 1.5
    z = (vb[3] - va[3]) / (sqrt(2) * se)
    row["paper_SE1.5pp_z"] = round(z, 2)
    row["paper_SE1.5pp_p"] = round(2 * (1 - stats.norm.cdf(abs(z))), 4)
    # 과제 수준: pass@5 (89과제 중 solved 수)
    m1, m2 = round(va[5] / 100 * tasks), round(vb[5] / 100 * tasks)
    row["pass5_tasks"] = (m1, m2)
    row["pass5_fisher_p"] = fisher(m1, tasks, m2, tasks)
    tb2[f"{m}|{a} vs {b}" if b != "SFTGRPO" else "8B GRPO vs OT-SFT GRPO"] = row
res["tb2_pass1"] = tb2
head = [("Qwen3-8B|GRPO vs ECHO"), ("OT-SFT|GRPO vs ECHO"), ("Qwen3-14B|GRPO vs ECHO")]
for tag in ("fisher_trial_level_p", "z_p_deff2", "z_p_deff4", "paper_SE1.5pp_p"):
    ps = [tb2[h][tag] for h in head]
    res[f"tb2_headline_holm_{tag}"] = {h: (round(p, 4), round(a, 4)) for h, p, a in zip(head, ps, holm(ps))}

# ---------- (d) 과제별 분포 복원 + 군집 부트스트랩 ----------
f3 = {0: 0.0}
for c in range(1, 6):
    f3[c] = 1 - comb(5 - c, 3) / comb(5, 3)


def feasible(v):
    c_tot, m5, tgt = round(v[3] / 100 * N), round(v[5] / 100 * tasks), v[4] / 100 * tasks
    out = []
    for n in itertools.product(range(m5 + 1), repeat=5):
        if sum(n) == m5 and sum((i + 1) * x for i, x in enumerate(n)) == c_tot and abs(sum(f3[i + 1] * x for i, x in enumerate(n)) - tgt) <= 0.005 / 100 * tasks + 1e-9:
            out.append(n)
    return out


def vec(n):
    a = []
    for i, x in enumerate(n):
        a += [i + 1] * x
    a += [0] * (tasks - len(a))
    return np.array(a)


boot = {}
B = 4000
for m in ("Qwen3-8B", "OT-SFT", "Qwen3-14B"):
    fa, fb = feasible(TABLE1[m]["GRPO"]), feasible(TABLE1[m]["ECHO"])
    ps_ind, ps_com, cis_ind, cis_com = [], [], [], []
    for na, nb in itertools.product(fa, fb):
        ca, cb = vec(na), vec(nb)
        idx_a = rng.integers(0, tasks, (B, tasks))
        idx_b = rng.integers(0, tasks, (B, tasks))
        d_ind = (cb[idx_b].mean(axis=1) - ca[idx_a].mean(axis=1)) / att * 100
        sa, sb = np.sort(ca), np.sort(cb)  # 순위 짝지음: 최대 양의 상관 경계
        idx = rng.integers(0, tasks, (B, tasks))
        d_com = (sb[idx].mean(axis=1) - sa[idx].mean(axis=1)) / att * 100
        obs = (cb.mean() - ca.mean()) / att * 100
        def p2(d):
            return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B))
        ps_ind.append(p2(d_ind)); ps_com.append(p2(d_com))
        cis_ind.append(tuple(np.percentile(d_ind, [2.5, 97.5]).round(2))); cis_com.append(tuple(np.percentile(d_com, [2.5, 97.5]).round(2)))
    boot[m] = {"n_feasible_pairs": len(ps_ind), "obs_diff_pp": round(obs, 2),
               "unpaired_p_range": [round(min(ps_ind), 4), round(max(ps_ind), 4)], "unpaired_CI95_example": cis_ind[0],
               "rank_paired_p_range": [round(min(ps_com), 4), round(max(ps_com), 4)], "rank_paired_CI95_example": cis_com[0]}
res["tb2_cluster_bootstrap"] = boot
res["tb2_cluster_bootstrap_note"] = "과제별 파일이 없어 pass@1/3/5 와 정합하는 과제별 성공 횟수 분포를 모두 열거해 가능한 조합의 p 범위를 낸다. 순위 짝지음은 같은 과제 점수가 같은 순서라는 가정(최대 상관)이라 실제보다 좁은 하한이다."

# ---------- 내부 평가 9칸: 시행 독립 + DEFF 민감도 ----------
internal = {}
rows = []
for m in ("Qwen3-8B", "OT-SFT", "Qwen3-14B"):
    for j, c in enumerate(COLS[:3]):
        t, a = EVAL[c]
        n = t * a
        pa, pb = TABLE1[m]["GRPO"][j] / 100, TABLE1[m]["ECHO"][j] / 100
        z1, p1 = z_p(pa, n, pb, n, 1.0)
        entry = {"diff_pp": round((pb - pa) * 100, 2), "N": n, "p_deff1": p1}
        for d in (2, 4, 8):
            entry[f"p_deff{d}"] = z_p(pa, n, pb, n, d)[1]
        # 논문 부록 B 의 "mean-of-100-task +-0.025 (Wilson)" 을 95% 반폭으로 읽은 경우
        se = 0.025 / 1.96
        zz = (pb - pa) / (sqrt(2) * se)
        entry["paper_pm0.025_p"] = 2 * (1 - stats.norm.cdf(abs(zz)))
        internal[f"{m}|{c}"] = entry
        rows.append(f"{m}|{c}")
for tag in ("p_deff1", "p_deff4", "paper_pm0.025_p"):
    ps = [internal[r][tag] for r in rows]
    for r, a in zip(rows, holm(ps)):
        internal[r][f"holm_{tag}"] = a
for v in internal.values():
    for k in list(v):
        if k.startswith("p_") or k.startswith("holm_") or k.startswith("paper_"):
            v[k] = float(f"{v[k]:.3g}")
res["internal_9cells"] = internal
res["internal_survivors"] = {tag: [r for r in rows if internal[r][f"holm_{tag}"] < 0.05] for tag in ("p_deff1", "p_deff4", "paper_pm0.025_p")}

# ---------- SFT 격차 회복 비율의 불확실성 ----------
gap = {}
base8 = TABLE4["GRPO"]; echo8 = TABLE4["ECHO"]; sft8 = TABLE4["SFT+GRPO"]
for j, c in enumerate(COLS):
    if j < 3:
        t, a = EVAL[c]; n = t * a
    elif j == 3:
        n = N
    else:
        n = None
    if n is None:
        continue
    pg, pe, ps_ = base8[j] / 100, echo8[j] / 100, sft8[j] / 100
    out = {}
    for d in (1, 4):
        sd = lambda p: sqrt(p * (1 - p) / n * d)
        L = rng.normal(pe, sd(pe), 20000) - rng.normal(pg, sd(pg), 20000)
        G = rng.normal(ps_, sd(ps_), 20000) - rng.normal(pg, sd(pg), 20000)
        # 같은 GRPO 표본을 공유하도록 다시 계산
        eg = rng.normal(pg, sd(pg), 20000)
        L = rng.normal(pe, sd(pe), 20000) - eg
        G = rng.normal(ps_, sd(ps_), 20000) - eg
        ratio = L / G
        ok = np.abs(G) > 1e-9
        out[f"deff{d}"] = {"ratio_pct_median": round(float(np.median(ratio) * 100), 1), "ratio_CI95_pct": [round(float(x), 1) for x in np.percentile(ratio * 100, [2.5, 97.5])],
                           "echo_minus_sft_CI95_pp": [round(float(x) * 100, 2) for x in np.percentile(rng.normal(pe, sd(pe), 20000) - rng.normal(ps_, sd(ps_), 20000), [2.5, 97.5])]}
    gap[c] = out
res["sft_gap_ratio_uncertainty"] = gap

# ---------- 표 3 타임아웃 ----------
t3 = {}
for m, d in TABLE3.items():
    g, e = d["timeout"]
    kg, ke = round(g / 100 * N), round(e / 100 * N)
    t3[m] = {"k": (kg, ke), "fisher_p": fisher(kg, N, ke, N), "p_deff4": z_p(kg / N, N, ke / N, N, 4)[1]}
res["table3_timeouts"] = t3

# ---------- 검증기 없는 적응(그림 5): n 미보고 -> 시나리오 ----------
f5 = {}
for tgt, flt, step, dpp, dval in FIG5:
    if tgt in ("PyTerm",):
        p0 = 0.113
    else:
        p0 = None
    if p0 is not None:
        for n in (100, 800):
            p1 = p0 + dpp / 100
            f5[f"{tgt}|n={n}"] = {"p_unpaired_z": round(z_p(p0, n, p1, n)[1], 4), "note": "n 은 가정(100과제 x1 또는 x8). 최고 단계 선택 후의 값이라 낙관적"}
res["verifier_free_scenarios"] = f5

(HERE / "significance_check_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
print(json.dumps({"tb2_pass1": {k: {kk: vv for kk, vv in v.items() if kk in ("diff_pp", "fisher_trial_level_p", "z_p_deff4", "paper_SE1.5pp_p", "pass5_fisher_p")} for k, v in tb2.items()},
                  "holm": {k: v for k, v in res.items() if k.startswith("tb2_headline")},
                  "boot": boot, "survivors": res["internal_survivors"], "t3": t3}, ensure_ascii=False, indent=1, default=float))
