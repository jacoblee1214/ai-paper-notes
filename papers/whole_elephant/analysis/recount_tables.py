"""표 재계산: 분모 격자, 평균 방식(거시 대 미시), 상대 개선율 산술, 상수 기준선, 구간."""
import json, math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import *

def wilson(k, n, z=1.959964):
    p = k/n; d = 1+z*z/n
    c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (c-h, c+h)

out = {}
# 1. 표 1 합계
out["table1"] = {"traces": sum(r[2] for r in TABLE1), "failed": sum(r[3] for r in TABLE1),
                 "fail_rate_by_system": {s: round(N[s]/sum(r[2] for r in TABLE1 if r[0]==s),3) for s in N}}
# 2. 표 2 격자: 단일 실행 k/n에 맞는 값 비율
fit = {"cells": 0, "fit_k_over_n": 0, "misfit": []}
for (s, g), row in T2.items():
    for ci, (a, st) in enumerate(row):
        for kind, v in (("agent", a), ("step", st)):
            fit["cells"] += 1
            n = N[s]; ok = any(abs(round(100*k/n, 1) - v) < 0.051 for k in range(n+1))
            fit["fit_k_over_n"] += ok
            if not ok: fit["misfit"].append((s, g, COLS[ci], kind, v))
out["grid_k_over_n"] = fit
# 3. All-avg가 거시 평균인가
macro_ok = 0; tot = 0; rows = []
for g in ("GT", "noGT"):
    for ci in range(5):
        for j, kind in ((0, "agent"), (1, "step")):
            vals = [T2[(s, g)][ci][j] for s in N]
            macro = sum(vals)/3
            micro = sum(T2[(s, g)][ci][j]*N[s] for s in N)/220
            rep = T2_ALLAVG[g][ci][j]
            tot += 1; macro_ok += abs(macro-rep) < 0.06
            rows.append((g, COLS[ci], kind, rep, round(macro,1), round(micro,1)))
out["allavg"] = {"macro_matches": macro_ok, "total": tot, "rows": rows}
# 4. 정적 에이전트 표 2 vs 표 3
out["t2_vs_t3"] = {"AAO_full": (T2_ALLAVG["GT"][0], T3["AAO"]["full"]), "Static_full": (T2_ALLAVG["GT"][3], T3["StaticAgentic"]["full"])}
# 5. 상대 개선율 대 절대 차이 (표 3)
rel = {}
for m, d in T3.items():
    f = d["full"]; o = d["no_meta_input"]
    rel[m] = {"agent_abs_pp": round(100*(f[0]-o[0]),1), "step_abs_pp": round(100*(f[1]-o[1]),1),
              "agent_rel": round(f[0]/o[0]-1, 3), "step_rel": round(f[1]/o[1]-1, 3)}
out["relative_vs_absolute"] = rel
# 6. 에이전트 수준 상수(최빈 유형) 기준선 대 방법
base = {}
micro_base = sum(FIG4_MAJ[s][1]/100*N[s] for s in N)/220
macro_base = sum(FIG4_MAJ[s][1] for s in N)/3
base["majority_type_micro_pct"] = round(100*micro_base, 1); base["majority_type_macro_pct"] = round(macro_base, 1)
base["per_system"] = {}
for s in N:
    maj = FIG4_MAJ[s][1]
    sa = T2[(s, "GT")][3][0]; aao = T2[(s, "GT")][0][0]
    k = round(sa/100*N[s]); lo, hi = wilson(k, N[s])
    base["per_system"][s] = {"majority_pct": maj, "static_agentic_pct": sa, "AAO_pct": aao, "static_k": k, "n": N[s],
                              "static_wilson95": [round(100*lo,1), round(100*hi,1)],
                              "baseline_inside_ci": lo*100 <= maj <= hi*100}
kk = sum(round(T2[(s, "GT")][3][0]/100*N[s]) for s in N)
lo, hi = wilson(kk, 220)
base["static_agentic_micro"] = {"k": kk, "n": 220, "pct": round(100*kk/220, 1), "wilson95": [round(100*lo,1), round(100*hi,1)]}
ka = sum(round(T2[(s, "GT")][0][0]/100*N[s]) for s in N); lo, hi = wilson(ka, 220)
base["AAO_micro"] = {"k": ka, "n": 220, "pct": round(100*ka/220, 1), "wilson95": [round(100*lo,1), round(100*hi,1)]}
# 출력 전용(표 3, 거시)에서의 비교: 0.51-0.54 대 최빈 기준선
base["output_only_agent_pct"] = {"AAO": 51, "Static": 54}
out["agent_baseline"] = base
# 7. 단계 수준: 균등 무작위와 히스토그램 최빈 구간 기준선
lengths = {"Captain-Agent": 20.5, "Magentic-One": 29.3}
step = {"uniform_over_avg_llm_calls_pct": {s: round(100/L, 1) for s, L in lengths.items()}}
# 히스토그램 폭: 막대 수와 값 범위로 정수 단계 수 추정
RANGE = {"Captain-Agent": (1, 23), "Magentic-One": (1, 47), "SWE-Agent": (3, 70)}
modal = {}
for s, bars in FIG6_BARS.items():
    lo_, hi_ = RANGE[s]; w = (hi_-lo_)/len(bars)
    i = max(range(len(bars)), key=lambda j: bars[j])
    e0, e1 = lo_+i*w, lo_+(i+1)*w
    ints = [t for t in range(int(math.ceil(e0)), int(math.ceil(e1))) if e0 <= t < e1]
    ints_n = max(1, len(ints))
    modal[s] = {"bin_count": bars[i], "bin_edges": [round(e0,2), round(e1,2)], "integer_steps_in_bin": ints_n,
                "const_step_lower_pct": round(100*bars[i]/ints_n/N[s], 1), "const_step_upper_pct": round(100*bars[i]/N[s], 1),
                "bars_sum": sum(bars), "n": N[s],
                "static_agentic_step_pct": T2[(s, "GT")][3][1], "dynamic_step_pct": T2[(s, "GT")][4][1], "AAO_step_pct": T2[(s, "GT")][0][1]}
step["modal_bin_constant"] = modal
out["step_baseline"] = step
# 8. 그림 5 대 표 2 일관성: 본문 유형별 값과 그림 4 점유율로 에이전트 수준 정확도 상한
cap_known = 0.49*0.22 + 0.15*0.53
cap_max = cap_known + 0.19 + 0.17
out["fig5_consistency"] = {"captain_known_part": round(cap_known, 3), "captain_upper_bound_if_type_recall": round(cap_max, 3),
                           "table2_captain_static_agent": 0.671, "table2_captain_static_step": 0.306,
                           "contradiction_if_agent_level": cap_max < 0.671}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recount_tables_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
