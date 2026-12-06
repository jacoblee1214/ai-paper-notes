"""논문 표 2·3 옮겨 적기(arXiv v1)와 산술 점검, 공개 표만으로 한 LLM 기준선 대비 검정, 재실행 비용 추정.
사용: (spectrum_fa/ 에서) python3 -I analysis/recompute_tables.py   (재실행 단계 수는 repo/data 의 answers.txt)
"""
import json, os, math
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "repo") + "/"
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]
out = {}
# ---- 표 2 (v1): (알고리즘 에이전트, 알고리즘 액션, 손수 에이전트, 손수 액션, 합계 에이전트, 합계 액션)
T2 = {"Random": (29.10, 19.06, 12.00, 4.16, 23.71, 14.36), "AAO": (51.12, 13.52, 53.44, 3.51, 51.85, 10.37), "SBS": (26.02, 15.31, 53.44, 8.77, 28.14, 13.25),
      "BS": (30.11, 16.59, 36.21, 6.90, 32.03, 13.54), "AAO(G)": (54.33, 12.50, 55.17, 5.27, 54.59, 10.22), "SBS(G)": (35.20, 25.51, 34.48, 7.02, 34.97, 19.68),
      "BS(G)": (44.13, 23.98, 51.72, 6.90, 46.52, 18.60), "Famas-Ochiai": (50.79, 19.84, 62.07, 25.86, 54.35, 21.74), "Famas-Tarantula": (0.0, 0.0, 8.62, 6.90, 2.72, 2.17),
      "Famas-Jaccard": (50.79, 19.84, 58.62, 22.41, 53.26, 20.65), "Famas-Dstar2": (50.00, 19.05, 60.34, 24.14, 53.26, 20.65), "Famas-Kulczynski2": (50.79, 19.84, 62.07, 24.14, 54.35, 21.20),
      "Famas": (55.56, 23.81, 62.07, 41.38, 57.61, 29.35)}
# 1. 합계 열이 (126, 58) 가중 평균인가
chk = {}
for m, v in T2.items():
    ag = (v[0] * 126 + v[2] * 58) / 184; ac = (v[1] * 126 + v[3] * 58) / 184
    chk[m] = dict(agent_weighted=round(ag, 2), agent_paper=v[4], action_weighted=round(ac, 2), action_paper=v[5])
out["total_column_weighted_check"] = chk
# 2. Random 행 자리 바뀜(who_and_when 03 §3 의 재계산 값: alg 단계 12.00, 손수 에이전트 19.06)을 바로잡은 합계
fix_ag = (29.10 * 126 + 19.06 * 58) / 184; fix_ac = (12.00 * 126 + 4.16 * 58) / 184
out["random_total_corrected"] = dict(agent=round(fix_ag, 2), action=round(fix_ac, 2), paper_agent=23.71, paper_action=14.36)
# 3. 본문 상대 개선 산술
def rel(a, b): return round(100 * (a - b) / b, 1)
out["relative_claims"] = {"vs_random_agent(paper 142.3)": rel(57.61, 23.71), "vs_random_action(paper 104.4)": rel(29.35, 14.36), "vs_SBS_agent(104.7)": rel(57.61, 28.14),
    "vs_AAO(G)_agent(5.5)": rel(57.61, 54.59), "vs_AAO(G)_action(187.2)": rel(29.35, 10.22), "vs_SBS(G)_action(49.1)": rel(29.35, 19.68), "vs_Ochiai_agent(6.0)": rel(57.61, 54.35),
    "vs_Ochiai_action(35.0)": rel(29.35, 21.74), "hand_action_vs_8.77(371.8, 본문은 'SBS with ground truth'라 하나 8.77은 정답 없는 SBS)": rel(41.38, 8.77),
    "vs_corrected_random_agent": rel(57.61, fix_ag), "vs_corrected_random_action": rel(29.35, fix_ac)}
# 4. Famas 셀을 k/N 으로
out["famas_cells"] = {"alg_agent": [70, 126, wilson(70, 126)], "alg_action": [30, 126, wilson(30, 126)], "hand_agent": [36, 58, wilson(36, 58)], "hand_action": [24, 58, wilson(24, 58)],
                      "total_agent": [106, 184, wilson(106, 184)], "total_action": [54, 184, wilson(54, 184)]}
# 5. 공개 표만으로 Famas 대 LLM 기준선 (비짝 Fisher, k=반올림, 손수 단계의 AAO·SBS는 N=57)
def k_of(p, n): return round(p * n / 100)
cmp = {}
for lvl, (famk, famn, col, nn) in {"hand_agent": (36, 58, 2, 58), "hand_action": (24, 58, 3, 58), "alg_agent": (70, 126, 0, 126), "alg_action": (30, 126, 1, 126)}.items():
    best = max((T2[m][col], m) for m in ("AAO", "SBS", "BS", "AAO(G)", "SBS(G)", "BS(G)"))
    kk = k_of(best[0], nn)
    _, p = stats.fisher_exact([[famk, famn - famk], [kk, nn - kk]])
    cmp[lvl] = dict(best_llm=best[1], best_pct=best[0], k_approx=kk, famas=f"{famk}/{famn}", fisher_p=p)
out["famas_vs_best_llm_unpaired_fisher"] = cmp
# 6. 재실행 비용 추정: answers.txt 의 세 번째 필드(실행 단계 수)
cost = {}
for b, gl in {"hand": ["gaia_level1", "gaia_level2", "gaia_level3", "assistantbench_medium", "assistantbench_hard"], "alg": ["algorithmgenerated_plan", "algorithmgenerated_normal"]}.items():
    steps = []; n = 0
    for g in gl:
        for t in os.listdir(R + f"data/trajectories/{g}"):
            tot = 0
            for l in open(R + f"data/trajectories/{g}/{t}/answers.txt", encoding="utf-8"):
                if l.startswith("[Expected"): break
                p = l.strip().split("###")
                if len(p) >= 3 and int(p[0]) < 20 and p[2].strip().isdigit(): tot += int(p[2])
            steps.append(tot); n += 1
    steps.sort()
    cost[b] = dict(tasks=n, replay_steps_per_task_mean=sum(steps) / n, replay_steps_per_task_median=steps[n // 2], replay_steps_total=sum(steps))
out["replay_cost_steps"] = cost
json.dump(out, open(os.path.join(HERE, "recompute_tables_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])
