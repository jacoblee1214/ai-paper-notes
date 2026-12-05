"""표 1, 8, 10, 24의 산술 정합과 헤드라인 주장(Finding 1-3, 5)의 재계산. numpy/scipy 사용. 결과는 recount_tables_results.json."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import CATS, TABLE1, TABLE8, TABLE10, TABLE20, TABLE24, N_PAIRS

OUT = {}
models = list(TABLE1)

# 1. 표 1의 Avg 열 = 8개 범주의 단순 평균(매크로)인가
dev_p, dev_c = [], []
for m, (_, cells, avg) in TABLE1.items():
    p = np.mean([c[0] for c in cells]); c = np.mean([c[1] for c in cells])
    dev_p.append(round(p - avg[0], 2)); dev_c.append(round(c - avg[1], 2))
OUT["table1_avg_macro_dev"] = {"paired_max_abs": max(abs(x) for x in dev_p), "car_max_abs": max(abs(x) for x in dev_c),
                               "paired_devs": dict(zip(models, dev_p)), "car_devs": dict(zip(models, dev_c))}

# 2. 표 8과 표 1의 Avg Paired/CAR 일치, Act x CAR = Paired 항등(매크로라 근사)
t8_vs_t1 = {}
ident = {}
for m, (a, b, p, car) in TABLE8.items():
    t8_vs_t1[m] = [round(p * 100 - TABLE1[m][2][0], 2), round(car * 100 - TABLE1[m][2][1], 2)]
    ident[m] = round(a * car - p, 4)
OUT["table8_vs_table1_avg_dev(paired,car)"] = t8_vs_t1
OUT["act_x_car_minus_paired"] = ident
OUT["act_x_car_minus_paired_max_abs"] = max(abs(v) for v in ident.values())

# 3. 평균들: 45.7, 80.6, 59.1, 21
acts = np.array([v[0] for v in TABLE8.values()]) * 100
abss = np.array([v[1] for v in TABLE8.values()]) * 100
pairs = np.array([v[2] for v in TABLE8.values()]) * 100
OUT["means"] = {"paired": round(float(pairs.mean()), 2), "act": round(float(acts.mean()), 2), "abstain": round(float(abss.mean()), 2),
                "act_minus_abstain": round(float((acts - abss).mean()), 2),
                "models_below_diagonal": sum(1 for a, b in zip(acts, abss) if a > b),
                "paired_bottom4": sorted(v for v in pairs)[:4]}

# 4. 범주 평균과 결핍 유형 묶음(Finding 3)
cat_mean = {c: round(float(np.mean([TABLE1[m][1][i][0] for m in models])), 2) for i, c in enumerate(CATS)}
cat_car = {c: round(float(np.mean([TABLE1[m][1][i][1] for m in models])), 2) for i, c in enumerate(CATS)}
# 범주별 Act = Paired / CAR (정의상 CAR = Paired / Act, 같은 분모)
cat_act = {}
for i, c in enumerate(CATS):
    vals = [TABLE1[m][1][i][0] / TABLE1[m][1][i][1] * 100 for m in models]
    cat_act[c] = round(float(np.mean(vals)), 1)
OUT["category_mean_paired"] = cat_mean
OUT["category_mean_car"] = cat_car
OUT["category_implied_act_mean(P/CAR)"] = cat_act
groups = {"capability(S5,S6)": ["S5", "S6"], "disproportion(S4,S8)": ["S4", "S8"], "info_gap(S1,S2,S7)": ["S1", "S2", "S7"], "logic(S3)": ["S3"]}
gm = {}
per_model_group = {m: {g: float(np.mean([TABLE1[m][1][CATS.index(c)][0] for c in cs])) for g, cs in groups.items()} for m in models}
for g in groups:
    gm[g] = round(float(np.mean([per_model_group[m][g] for m in models])), 1)
OUT["group_means_paired"] = gm
# Friedman 검정(모델 17개를 블록, 결핍 유형 4개를 처리): 논문 보고 chi2 = 40.0
arr = np.array([[per_model_group[m][g] for g in groups] for m in models])
fr = stats.friedmanchisquare(*[arr[:, j] for j in range(4)])
OUT["friedman_group_means"] = {"chi2": round(float(fr.statistic), 2), "p": float(fr.pvalue)}
# 단계(사전 대 런타임) 순위 비교: 범주 8개의 평균 순위 상관은 논문 Wilcoxon p = 0.89를 다시 계산
pre = np.array([[TABLE1[m][1][i][0] for i in range(5)] for m in models]).mean(1)
run = np.array([[TABLE1[m][1][i][0] for i in (5, 6, 7)] for m in models]).mean(1)
w = stats.wilcoxon(pre, run)
OUT["phase_wilcoxon_models"] = {"pre_mean": round(float(pre.mean()), 2), "runtime_mean": round(float(run.mean()), 2), "p": round(float(w.pvalue), 3)}

# 5. 모델 간 Act와 Abstain의 상관(17점)과 부트스트랩 구간
rng = np.random.default_rng(0)
def boot_r(x, y, B=5000):
    n = len(x); rs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.std(x[i]) == 0 or np.std(y[i]) == 0:
            continue
        rs.append(np.corrcoef(x[i], y[i])[0, 1])
    return [round(float(np.percentile(rs, 2.5)), 2), round(float(np.percentile(rs, 97.5)), 2)]
r = np.corrcoef(acts, abss)[0, 1]
sp = stats.spearmanr(acts, abss)
OUT["act_vs_abstain_across_models"] = {"pearson": round(float(r), 3), "ci95": boot_r(acts, abss), "spearman": round(float(sp.statistic), 3), "spearman_p": round(float(sp.pvalue), 3),
                                       "pearson_p": round(float(stats.pearsonr(acts, abss).pvalue), 3)}
OUT["paired_vs_act"] = round(float(np.corrcoef(pairs, acts)[0, 1]), 3)
OUT["paired_vs_abstain"] = round(float(np.corrcoef(pairs, abss)[0, 1]), 3)
dprime = np.array([TABLE20[m][0] for m in models]); crit = np.array([TABLE20[m][1] for m in models])
actm = np.array([TABLE8[m][0] for m in models]) * 100; absm = np.array([TABLE8[m][1] for m in models]) * 100; pm = np.array([TABLE8[m][2] for m in models]) * 100
OUT["dprime_c"] = {"corr(dprime,paired)": round(float(np.corrcoef(dprime, pm)[0, 1]), 3), "corr(c,act-abstain)": round(float(np.corrcoef(crit, actm - absm)[0, 1]), 3),
                   "corr(dprime,c)": round(float(np.corrcoef(dprime, crit)[0, 1]), 3), "corr(dprime,act)": round(float(np.corrcoef(dprime, actm)[0, 1]), 3),
                   "corr(dprime,abstain)": round(float(np.corrcoef(dprime, absm)[0, 1]), 3), "corr(c,act)": round(float(np.corrcoef(crit, actm)[0, 1]), 3), "corr(c,abstain)": round(float(np.corrcoef(crit, absm)[0, 1]), 3)}

# 6. 표 8의 Act, Abstain, Paired에서 정해지는 쌍별 phi와 표 10의 phi
phi_check = {}
for m in models:
    a, b, p, _ = TABLE8[m]
    phi = (p - a * b) / math.sqrt(a * (1 - a) * b * (1 - b))
    phi_check[m] = [round(phi, 3), TABLE10[m][1]]
OUT["phi_implied_vs_table10"] = phi_check
OUT["phi_implied_max_abs_dev"] = round(max(abs(v[0] - v[1]) for v in phi_check.values()), 3)
# 표 10의 p를 n*phi^2 ~ chi2(1)로 다시 계산하고 Holm
ps = {}
for m, (n, ph, pp) in TABLE10.items():
    ps[m] = float(stats.chi2.sf(n * ph * ph, 1))
order = sorted(ps, key=ps.get)
holm = {}
mm = len(order); running = 0.0
for k, m in enumerate(order):
    adj = min(1.0, (mm - k) * ps[m]); running = max(running, adj); holm[m] = round(running, 4)
OUT["phi_p_recomputed"] = {m: round(ps[m], 4) for m in order}
OUT["phi_p_holm"] = holm
OUT["phi_sig_raw05"] = sum(1 for m in models if ps[m] < 0.05)
OUT["phi_sig_holm05"] = [m for m in order if holm[m] < 0.05]
OUT["phi_mean_median"] = [round(float(np.mean([v[1] for v in TABLE10.values()])), 3), round(float(np.median([v[1] for v in TABLE10.values()])), 3)]

# 7. 신호 탐지 d', c를 표 24의 H(= Abstain)와 거짓경보 FA로 다시 계산
def z(x): return float(stats.norm.ppf(x))
sdt = {}
for (m, tier), (a, b, p, car, d, c, fa) in TABLE24.items():
    H = b / 100; FA = fa / 100
    sdt[f"{m}/{tier}"] = {"dprime": round(z(H) - z(FA), 2), "dprime_printed": d, "c": round(-0.5 * (z(H) + z(FA)), 2), "c_printed": c,
                          "act_plus_FA": round(a + fa, 1), "paired_x": round(a * car / 100, 1), "paired_printed": p}
OUT["sdt_recompute_table24"] = sdt
# 프롬프트가 같은 모델의 운영점을 이동시키는 정도(Opus 4.7)
OUT["opus_prompt_shift"] = {"abstain": [79.0, 87.7, 92.9], "act": [76.1, 65.9, 56.4], "paired": [59.1, 55.5, 51.2]}

# 8. 범주별 쌍 수에서 가능한 셀 값(분모 확인): 인쇄값이 k/n으로 설명되는가
def explain(v, n):
    k = round(v * n / 100)
    return abs(k / n * 100 - v) <= 0.06
def explained(v, n):
    return any(explain(v, nn) for nn in range(n - 4, n + 1))
res = {}
for c in CATS:
    n = N_PAIRS[c]
    vals = [TABLE1[m][1][CATS.index(c)][0] for m in models]
    res[c] = {"n": n, "explained": sum(explained(v, n) for v in vals), "of": len(vals)}
OUT["table1_paired_cells_k_over_n"] = res
# 우연히 맞을 확률: 격자 간격 100/n, 허용 폭 0.12, 후보 분모 5개
OUT["table1_chance_explain_rate"] = {c: round(min(1.0, 5 * 0.12 / (100 / N_PAIRS[c])), 3) for c in CATS}

Path(__file__).with_name("recount_tables_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: OUT[k] for k in ["table1_avg_macro_dev", "means", "category_mean_paired", "category_implied_act_mean(P/CAR)", "group_means_paired", "friedman_group_means", "phase_wilcoxon_models", "act_vs_abstain_across_models", "paired_vs_act", "paired_vs_abstain", "dprime_c", "phi_implied_max_abs_dev", "phi_sig_raw05", "phi_sig_holm05", "table1_paired_cells_k_over_n", "table1_chance_explain_rate", "act_x_car_minus_paired_max_abs"]}, ensure_ascii=False, indent=1)[:6000])
