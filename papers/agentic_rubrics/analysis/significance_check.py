"""표본 오차 점검. 입력은 논문 표(table_data.py)뿐이라 문항별 결과가 없다. 그래서
 (1) 문항 500개의 이항 표본 오차(Wilson, 짝 없음)와
 (2) 짝지은 McNemar의 민감도(불일치 문항 수 D를 모르므로 D의 범위를 바꿔 p를 계산)
 만 한다. D의 상한은 오라클·무작위 값에서 나오고(혼합 과제 수), 두 선택 규칙이 독립이라고 둔 값 D_ind가 보수적 기준이다.
결과: significance_check_results.json
실행: 이 폴더에서 python3 -I significance_check.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import norm
from table_data import *

HERE = os.path.dirname(os.path.abspath(__file__))
n = N_TASKS
res = {}

def wilson(p, n, z=1.959964):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]

# 1. Wilson 구간과 짝 없는 z
w = {}
for gi, g in enumerate(["Qwen3-32B", "Qwen3-Coder"]):
    w[g] = {k: {"best16": v[gi], "wilson95": wilson(v[gi] / 100, n)} for k, v in FIG2.items()}
res["wilson"] = w
unp = {}
for gi, g in enumerate(["Qwen3-32B", "Qwen3-Coder"]):
    r = FIG2["Agentic Rubrics"][gi] / 100
    for b in BASELINES:
        q = FIG2[b][gi] / 100
        se = np.sqrt(r * (1 - r) / n + q * (1 - q) / n)
        z = (r - q) / se
        unp[f"{g} 루브릭 대 {b}"] = {"diff_pp": round(100 * (r - q), 1), "z_unpaired": round(z, 2), "p": round(2 * (1 - norm.cdf(abs(z))), 3)}
res["unpaired"] = unp
res["table2_pm_vs_binomial_se"] = {k: [v[1], round(100 * np.sqrt(v[0] / 100 * (1 - v[0] / 100) / n), 2)] for k, v in TABLE2.items()}

# 2. 혼합 과제 수의 범위 (오라클·무작위에서)
mix = {}
for gi, g in enumerate(["Qwen3-32B", "Qwen3-Coder"]):
    O = FIG2["Oracle Pass@16"][gi] * n / 100                      # 하나라도 맞히는 과제 수
    S = FIG2["Random Pass@16"][gi] / 100 * n * K                  # 합계 해결 롤아웃 수
    a_max = int((S - O) // (K - 1))                               # 16개 모두 맞는 과제 수의 상한
    mix[g] = {"oracle_tasks": O, "solved_rollouts": S, "all16_tasks_max": a_max, "mixed_tasks_range": [O - a_max, O]}
res["mixed_tasks"] = mix

def p_from(delta_tasks, D):
    return float(2 * (1 - norm.cdf(abs(delta_tasks) / np.sqrt(D))))

# 3. 비교별 D*(p=0.05가 되는 불일치 수)와 독립 가정 D_ind에서의 p
def d_ind(gi, sel_v, sel_w, a):
    O = FIG2["Oracle Pass@16"][gi] * n / 100
    m = O - a
    sv = (sel_v * n / 100 - a) / m; sw = (sel_w * n / 100 - a) / m
    return m * (sv * (1 - sw) + sw * (1 - sv)), m

comps = []
for gi, g in enumerate(["Qwen3-32B", "Qwen3-Coder"]):
    for b in BASELINES:
        comps.append((f"{g} 루브릭 대 {b}", gi, FIG2["Agentic Rubrics"][gi], FIG2[b][gi]))
comps.append(("Qwen3-32B 루브릭 대 표4 패치 유사도(36.6)", 0, 40.6, 36.6))
comps.append(("Qwen3-32B 에이전트 루브릭 대 비에이전트 루브릭(36.6)", 0, 40.6, 36.6))
comps.append(("Qwen3-Coder 에이전트 루브릭 대 비에이전트 루브릭(52.8)", 1, 54.2, 52.8))
comps.append(("Qwen3-Coder 판정 mini 대 high (같은 루브릭)", 1, 55.0, 52.6))
comps.append(("Qwen3-Coder Qwen 루브릭 에이전트(약 45) 대 패치 분류기", 1, 50.2, 45.0))
paired = []
for name, gi, v, w_ in comps:
    delta = (v - w_) * n / 100
    d_star = (delta / 1.959964) ** 2
    row = {"comparison": name, "delta_pp": round(v - w_, 1), "delta_tasks": round(delta, 1), "D_star_for_p05": round(d_star, 1)}
    a_lo, a_hi = 0, mix[["Qwen3-32B", "Qwen3-Coder"][gi]]["all16_tasks_max"]
    ps = []
    for a in (a_lo, a_hi):
        D, m = d_ind(gi, v, w_, a)
        ps.append({"a": a, "m": m, "D_ind": round(D, 1), "p_at_D_ind": round(p_from(delta, D), 4), "p_at_half_D_ind": round(p_from(delta, D / 2), 4)})
    row["scenarios"] = ps
    row["D_ind_over_D_star"] = [round(p["D_ind"] / d_star, 2) for p in ps]
    paired.append(row)
res["paired_sensitivity"] = paired

# 4. Holm: 주된 비교 8개(2 생성기 x 4 기준선), D_ind(a=0과 a=a_max의 중간)에서의 p
main = [r for r in paired if r["comparison"].count("루브릭 대") and "표4" not in r["comparison"] and "비에이전트" not in r["comparison"]]
def holm(ps, alpha=0.05):
    order = np.argsort(ps); m = len(ps); out = [None] * m
    run = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * ps[i]); run = max(run, adj); out[i] = run
    return out
for key, lab in [(0, "a=0"), (1, "a=a_max")]:
    ps = [r["scenarios"][key]["p_at_D_ind"] for r in main]
    hp = holm(ps)
    res[f"holm_main8_{lab}"] = {r["comparison"]: [round(p, 4), round(h, 4)] for r, p, h in zip(main, ps, hp)}
res["note"] = ("D_ind는 두 규칙이 서로 독립으로 고른다는 보수적 값이다. 두 검증기가 같은 좋은 패치를 자주 고르면 D가 작아져 p는 더 작아진다. "
               "반대로 D가 D_star보다 크면 유의하지 않다. 문항별 결과가 없어 어느 쪽인지는 알 수 없다.")
# 5. 그림 5 효용 비율의 표본 오차: 건수가 없어 n에 따른 Wilson 폭만 제시
res["fig5_wilson_width_by_n"] = {str(m): wilson(0.54, m) for m in (30, 60, 100, 200, 400)}

json.dump(res, open(os.path.join(HERE, "significance_check_results.json"), "w"), ensure_ascii=False, indent=1)
for k in ["mixed_tasks", "unpaired"]:
    print(k, json.dumps(res[k], ensure_ascii=False))
for r in paired: print(json.dumps(r, ensure_ascii=False))
for k in ("holm_main8_a=0", "holm_main8_a=a_max"): print(k, json.dumps(res[k], ensure_ascii=False))
print(res["table2_pm_vs_binomial_se"]); print(res["fig5_wilson_width_by_n"])
