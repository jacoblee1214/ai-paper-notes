"""Agent-as-a-Judge(arXiv:2410.10934v2) 표 재계산과 통계 점검.
입력: analysis/devai_labels.json (extract_labels.py가 만든, 저자 공개 판정 파일의 요약)
출력: analysis/recompute_results.json
numpy만 쓰는 결정적 계산이다(부트스트랩은 고정 시드, 2,000회, 과제 55개를 군집으로 재표집).
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "devai_labels.json")))
rows = D["rows"]
DEV = ["MetaGPT", "GPT-Pilot", "OpenHands"]
rng_seed = 20241014
B = 2000

task = np.array([r["task"] for r in rows])
n = len(rows)
tasks = sorted(set(task.tolist()))
idx_by_task = {t: np.where(task == t)[0] for t in tasks}

# 선행 요구 사항(직접 목록이 이미 전이 폐쇄인지 확인)
key = {(r["task"], r["req"]): i for i, r in enumerate(rows)}
prereq_idx = [[key[(r["task"], p)] for p in r["prereq"]] for r in rows]

def arr(name):
    v = [r[name] for r in rows]
    assert all(x in (True, False) for x in v), name
    return np.array(v, dtype=bool)

def dep_met(lab):
    # (D): 요구 사항이 만족이고 선행 요구 사항이 모두 만족
    return np.array([lab[i] and all(lab[j] for j in prereq_idx[i]) for i in range(n)])

def solve_rate(lab):
    return float(np.mean([lab[idx_by_task[t]].all() for t in tasks]))

def wilson(k, m, z=1.959964):
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return [c - h, c + h]

def binom_two_sided(b, c):
    # 정확 McNemar: 불일치 b+c개 중 b가 한쪽일 확률(양측)
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m
    return min(1.0, 2 * p)

def stats(h, a):
    tp = int(np.sum(h & a)); tn = int(np.sum(~h & ~a)); fp = int(np.sum(~h & a)); fn = int(np.sum(h & ~a))
    acc = (tp + tn) / len(h)
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    po = acc
    pe = (np.mean(h) * np.mean(a)) + (np.mean(~h) * np.mean(~a))
    kappa = (po - pe) / (1 - pe)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, acc=acc, sens=sens, spec=spec, prec=prec, J=sens + spec - 1, kappa=float(kappa))

out = {"n_requirements_judged": n, "n_tasks": len(tasks), "n_released_instance_reqs": int(sum(r["in_released_instance"] for r in rows)),
       "n_preferences": D["n_preferences"]}

# --- 표 2 재계산(사람 합의)와 표 3 gray-box Agent-as-a-Judge ---
paper_t2 = {"MetaGPT": (22.13, 6.55, 0.00), "GPT-Pilot": (44.80, 28.96, 1.81), "OpenHands": (42.89, 28.68, 1.81)}
# 표 3의 두 Agent 블록(첫 블록=black-box, 둘째=gray-box): 요구 사항 충족율(I), (D), 풀이율, 정렬률
paper_gray = {"MetaGPT": (23.49, 6.01, 0.0, 92.07), "GPT-Pilot": (46.44, 30.60, 5.45, 86.61), "OpenHands": (43.44, 28.14, 3.63, 90.16)}
res = {}
rng = np.random.default_rng(rng_seed)
boot_idx = [np.concatenate([idx_by_task[t] for t in rng.choice(tasks, size=len(tasks), replace=True)]) for _ in range(B)]
pvals = []
for d in DEV:
    h = arr(d + "_human"); a = arr(d + "_agent_gray")
    r = {}
    r["human"] = dict(I=float(h.mean()), D=float(dep_met(h).mean()), solve=solve_rate(h), n_pos=int(h.sum()),
                      paper_I_D_solve=paper_t2[d])
    r["agent_gray"] = dict(I=float(a.mean()), D=float(dep_met(a).mean()), solve=solve_rate(a), n_pos=int(a.sum()),
                           paper_I_D_solve_align=paper_gray[d])
    s = stats(h, a)
    r["agent_gray"].update(s)
    r["agent_gray"]["acc_wilson"] = wilson(s["tp"] + s["tn"], n)
    r["agent_gray"]["shift_I"] = abs(a.mean() - h.mean())
    # 상수 바닥: 모두 실패 / 모두 통과 / 기준률
    base = float(h.mean())
    r["floors"] = dict(all_fail=1 - base, all_pass=base, prior_matched_random=base * base + (1 - base) ** 2)
    # 에이전트 대 '모두 실패' 짝 비교(같은 요구 사항): b = 에이전트만 맞음, c = 모두실패만 맞음
    allfail_correct = ~h; agent_correct = (a == h)
    b = int(np.sum(agent_correct & ~allfail_correct)); c = int(np.sum(~agent_correct & allfail_correct))
    p = binom_two_sided(b, c); pvals.append(p)
    r["vs_all_fail"] = dict(b_agent_only=b, c_allfail_only=c, mcnemar_exact_p=p)
    # 과제 군집 부트스트랩
    acc_b = []; gap_b = []; J_b = []; sens_b = []; spec_b = []
    for bi in boot_idx:
        hb, ab = h[bi], a[bi]
        acc_b.append(float((hb == ab).mean())); gap_b.append(float((hb == ab).mean() - (1 - hb.mean())))
        tp = np.sum(hb & ab); fn = np.sum(hb & ~ab); tn = np.sum(~hb & ~ab); fp = np.sum(~hb & ab)
        se = tp / (tp + fn) if tp + fn else np.nan; sp = tn / (tn + fp) if tn + fp else np.nan
        sens_b.append(se); spec_b.append(sp); J_b.append(se + sp - 1)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    r["cluster_boot"] = dict(acc=q(acc_b), acc_minus_all_fail=q(gap_b), sens=q(sens_b), spec=q(spec_b), J=q(J_b))
    # 바닥 보정: 정렬률이 아니라 정보량 지표
    r["agent_gray"]["acc_minus_all_fail"] = s["acc"] - (1 - base)
    # 선행 요구 사항 미충족 항목 위의 정확도
    blocked = np.array([any(not h[j] for j in prereq_idx[i]) for i in range(n)])
    r["blocked_by_unmet_prereq"] = dict(n=int(blocked.sum()), human_pos=int(h[blocked].sum()),
                                        agent_acc_blocked=float((a == h)[blocked].mean()), agent_acc_free=float((a == h)[~blocked].mean()),
                                        n_free=int((~blocked).sum()), free_pos_rate=float(h[~blocked].mean()))
    res[d] = r
# Holm
order = np.argsort(pvals); m = len(pvals); holm = [None] * m; run = 0.0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * pvals[i]); holm[i] = min(1.0, run)
for d, hp in zip(DEV, holm):
    res[d]["vs_all_fail"]["holm_p"] = hp
out["per_developer"] = res

# --- 풀링(세 개발자 x 요구 사항 1098개) ---
H = np.concatenate([arr(d + "_human") for d in DEV]); A = np.concatenate([arr(d + "_agent_gray") for d in DEV])
T3 = np.concatenate([task for _ in DEV])
s = stats(H, A)
pool_idx = {t: np.where(T3 == t)[0] for t in tasks}
rng2 = np.random.default_rng(rng_seed + 1)
J_b = []; acc_b = []; gap_b = []
for _ in range(B):
    bi = np.concatenate([pool_idx[t] for t in rng2.choice(tasks, size=len(tasks), replace=True)])
    hb, ab = H[bi], A[bi]
    tp = np.sum(hb & ab); fn = np.sum(hb & ~ab); tn = np.sum(~hb & ~ab); fp = np.sum(~hb & ab)
    J_b.append(tp / (tp + fn) + tn / (tn + fp) - 1); acc_b.append(float((hb == ab).mean())); gap_b.append(float((hb == ab).mean() - (1 - hb.mean())))
out["pooled"] = dict(n=int(len(H)), **s, human_pos_rate=float(H.mean()), all_fail_floor=float(1 - H.mean()),
                     acc_wilson=wilson(s["tp"] + s["tn"], len(H)),
                     acc_boot=[float(np.percentile(acc_b, 2.5)), float(np.percentile(acc_b, 97.5))],
                     J_boot=[float(np.percentile(J_b, 2.5)), float(np.percentile(J_b, 97.5))],
                     gap_boot=[float(np.percentile(gap_b, 2.5)), float(np.percentile(gap_b, 97.5))])
# 군집 효과(설계 효과) 대략치: 과제 단위 평균 정확도의 분산으로 본 유효 표본
acc_task = np.array([np.mean(H[pool_idx[t]] == A[pool_idx[t]]) for t in tasks]); w = np.array([len(pool_idx[t]) for t in tasks])
p_hat = s["acc"]; var_cluster = np.sum((w * (acc_task - p_hat)) ** 2) / (w.sum() ** 2) * len(tasks) / (len(tasks) - 1)
var_srs = p_hat * (1 - p_hat) / len(H)
out["pooled"]["design_effect"] = float(var_cluster / var_srs)
out["pooled"]["cluster_se"] = float(math.sqrt(var_cluster)); out["pooled"]["srs_se"] = float(math.sqrt(var_srs))

# --- 논문 표 3의 정렬률을 요구 사항 개수로 바꾸고 바닥과 비교 ---
human_pos = {d: int(arr(d + "_human").sum()) for d in DEV}
floor = {d: 1 - human_pos[d] / n for d in DEV}
paper_align = {
    "LLM black-box": {"MetaGPT": 84.15, "GPT-Pilot": 65.30, "OpenHands": 60.38},
    "Agent black-box": {"MetaGPT": 88.52, "GPT-Pilot": 83.88, "OpenHands": 90.44},
    "LLM gray-box": {"MetaGPT": 68.86, "GPT-Pilot": 71.85, "OpenHands": 70.76},
    "Agent gray-box": {"MetaGPT": 92.07, "GPT-Pilot": 86.61, "OpenHands": 90.16},
    "human 38bb": {"MetaGPT": 92.63, "GPT-Pilot": 90.98, "OpenHands": 89.89},
    "human cn9o": {"MetaGPT": 83.33, "GPT-Pilot": 76.23, "OpenHands": 78.15},
    "human 231a": {"MetaGPT": 92.07, "GPT-Pilot": 87.43, "OpenHands": 89.07},
    "human majority": {"MetaGPT": 95.08, "GPT-Pilot": 93.98, "OpenHands": 94.26},
}
tab = {}
for name, v in paper_align.items():
    tab[name] = {}
    for d in DEV:
        k = round(v[d] / 100 * n)
        tab[name][d] = dict(paper_pct=v[d], k_of_366=k, pct_366=100 * k / n, pct_365_check=100 * round(v[d] / 100 * 365) / 365,
                            integral_366=abs(100 * k / n - v[d]) < 0.011, wilson=wilson(k, n), minus_all_fail_pp=v[d] - 100 * floor[d])
out["alignment_table_in_counts"] = tab
out["all_fail_floor_pct"] = {d: 100 * floor[d] for d in DEV}
out["human_pos_counts"] = human_pos

# 최소 검출 가능 차이: 과제 군집 SE로 본 정렬률 차이의 95% 반폭(%p) (짝 상관 0 가정은 보수적)
out["detectable_diff_pp_two_independent_judges_rough"] = float(1.96 * math.sqrt(2) * out["pooled"]["cluster_se"] * 100)

# --- 사람 개별 판정자 대 에이전트: 0.27%p는 요구 사항 몇 개인가 ---
out["agent_vs_best_human_gap_items"] = dict(OpenHands_agent_black=331 - 329, OpenHands_agent_gray=330 - 329)

# --- 비용·시간 산술 ---
hours = [16.5, 19.5, 22.0]; r2 = 9.5
h_total = sum(hours) + 3 * r2
cost_h = h_total * 15
agent_cost = 30.58; agent_min = 118.43
llm_cost = 29.63; llm_min = 10.99
out["cost"] = dict(
    first_round_hours=sum(hours), second_round_person_hours=3 * r2, total_hours=h_total, human_cost_usd=cost_h,
    agent_cost_ratio=agent_cost / cost_h, agent_time_ratio=agent_min / (h_total * 60),
    saving_cost=1 - agent_cost / cost_h, saving_time=1 - agent_min / (h_total * 60),
    paper_sec44_claim=dict(cost_pct=2.29, time_pct=2.36), paper_intro_claim=dict(time_saving=97.72, cost_saving=97.64),
    llm_cost_vs_agent=agent_cost / llm_cost, llm_time_ratio=llm_min / agent_min,
    cost_per_requirement_agent=agent_cost / (3 * n), cost_per_requirement_human=cost_h / (3 * n),
    note="30.58달러가 세 개발자 전체인지 한 개발자인지 논문에 없음. 사람 86.5시간은 세 개발자 전체")
t1_cost = [1.19, 3.92, 6.38]; t1_time = [775.29, 1622.38, 362.41]
out["table1"] = dict(mean_cost=sum(t1_cost) / 3, eval_cost_per_system=sum(t1_cost) / 3 * 55, eval_hours_per_system=sum(t1_time) / 3 * 55 / 3600,
                     paper="210.65 USD, 14 hours")
# 사람 평가 라벨링 비용을 요구 사항당 사람 시간으로
out["human_minutes_per_requirement_judgment"] = h_total * 60 / (3 * n)

# --- 절제(표 5)를 요구 사항 개수로: 같은 합의 라벨로 구성을 고름 ---
abl = {"+ask": 65.03, "+graph": 75.95, "+read": 82.24, "+locate": 90.44, "+search": 86.06, "+retrieve": 90.16, "+planning": 88.52, "+memory": 87.97}
out["ablation_counts"] = {k: dict(pct=v, k=round(v / 100 * n), integral=abs(100 * round(v / 100 * n) / n - v) < 0.011, wilson=wilson(round(v / 100 * n), n)) for k, v in abl.items()}
out["ablation_locate_vs_retrieve_items"] = round(0.9044 * n) - round(0.9016 * n)
# 선택 이득의 거친 경계: 같은 366개로 8개 구성을 비교해 최고를 고를 때 보고값이 오르는 최대치는 구성 간 차이로 제한
out["ablation_range_items"] = [round(max(abl.values()) / 100 * n), round(min(abl.values()) / 100 * n)]


# --- 논문 표 3의 (a)행(요구 사항 충족율 I)과 정렬률만으로 판정자의 민감도·특이도·J를 역산 ---
# 정렬률 acc, 판정자 양성률 q, 사람 양성률 p: FP+FN = 1-acc, FP-FN = q-p  (모두 요구 사항 비율)
# 논문 값은 소수 둘째 자리에서 버림이라 +-0.01%p 오차가 있다.
paper_q = {"LLM black-box": {"MetaGPT": 19.39, "GPT-Pilot": 12.56, "OpenHands": 11.47},
           "Agent black-box": {"MetaGPT": 25.40, "GPT-Pilot": 53.00, "OpenHands": 42.62},
           "LLM gray-box": {"MetaGPT": 28.68, "GPT-Pilot": 38.79, "OpenHands": 43.16},
           "Agent gray-box": {"MetaGPT": 23.49, "GPT-Pilot": 46.44, "OpenHands": 43.44}}
p_paper = {"MetaGPT": 22.13, "GPT-Pilot": 44.80, "OpenHands": 42.89}
der = {}
for name, qs in paper_q.items():
    der[name] = {}
    for d in DEV:
        acc = paper_align[name][d] / 100; q_ = qs[d] / 100; p_ = p_paper[d] / 100
        fp = ((1 - acc) + (q_ - p_)) / 2; fn = ((1 - acc) - (q_ - p_)) / 2
        sens = (p_ - fn) / p_; spec = 1 - fp / (1 - p_)
        se_acc = math.sqrt(acc * (1 - acc) / n * out["pooled"]["design_effect"])
        der[name][d] = dict(acc=acc, floor_all_fail=1 - p_, acc_minus_floor_pp=100 * (acc - (1 - p_)), rough_z_vs_floor=(acc - (1 - p_)) / se_acc,
                            fp=fp, fn=fn, sens=sens, spec=spec, J=sens + spec - 1)
out["derived_from_published_table3"] = der
for name in der:
    print(name, {d: (round(100 * v["acc_minus_floor_pp"] / 100, 1), round(v["rough_z_vs_floor"], 1), round(v["sens"], 2), round(v["spec"], 2), round(v["J"], 2)) for d, v in der[name].items()})

# --- 카메라 레디(PMLR) 판 부록 P와 부록 O의 산술 (PMLR 판은 .scratch에서 읽은 것, 본 저장소에는 넣지 않음) ---
def non_integral_denoms(pct, lo=20, hi=400):
    return [m for m in range(lo, hi + 1) if abs(round(pct / 100 * m) / m * 100 - pct) < 0.006]
out["pmlr_appendix_P"] = dict(
    n_req_stated=42, stated={"majority10_vs_consensus_main_text": 95.23, "majority10_vs_majority3_appendix": 97.67, "majority3_vs_consensus_7tasks": 92.85},
    k_of_42={k: round(v / 100 * 42) for k, v in {"95.23": 95.23, "92.85": 92.85, "97.67": 97.67}.items()},
    pct_if_k={str(k): 100 * k / 42 for k in (39, 40, 41, 42)},
    denominators_for_97_67_up_to_60=non_integral_denoms(97.67, 20, 60),
    wilson_40_of_42=wilson(40, 42), wilson_39_of_42=wilson(39, 42),
    note="97.67%는 42개 요구 사항으로 만들 수 없다(41/42=97.62, 42/42=100). 43개 중 42개일 때의 값")
out["pmlr_appendix_O_backbones"] = {k: dict(pct=v, denominators_le_366=non_integral_denoms(v, 20, 366)[-3:]) for k, v in
    {"Llama 3.2 90B": 87.76, "Qwen Coder 2.5 32B": 88.73, "GPT-4o": 90.16, "Claude 3.5 Sonnet": 92.95}.items()}
common = set(non_integral_denoms(87.76, 20, 1100)) & set(non_integral_denoms(88.73, 20, 1100)) & set(non_integral_denoms(92.95, 20, 1100))
out["pmlr_appendix_O_common_denominator_le_1100"] = sorted(common)[:5]
# 표 7(retrieve, GPT-Pilot gray-box)와 표 5, 6 개수
t7 = {"without retrieve": 83.88, "with retrieve (gray)": 86.61, "traj head": 86.61, "traj middle": 85.52, "traj tail": 82.51,
      "step head": 86.34, "step middle": 86.61, "step tail": 83.88}
out["table7_counts"] = {k: round(v / 100 * n) for k, v in t7.items()}
out["table6_counts"] = {k: round(v / 100 * n) for k, v in {"BM25": 86.06, "SBERT": 87.70, "fuzzy": 85.52, "none": 90.44}.items()}
# 사람 합의 라벨(공개 파일)과 논문 표 2의 차이
hum = res["GPT-Pilot"]["human"]
out["file_vs_paper_table2"] = dict(
    GPT_Pilot_I_file=hum["n_pos"], GPT_Pilot_I_paper_k=164, GPT_Pilot_solve_tasks_file=int(round(hum["solve"] * 55)), GPT_Pilot_solve_tasks_paper=1,
    note="공개 판정 파일(2024-10-16 릴리스 이후 변경 없음)의 GPT-Pilot 합의 라벨은 163개 충족, 전부 충족한 과제 5개. 논문 표 2는 164개(44.80%)와 1개(1.81%)")
print("P", out["pmlr_appendix_P"]); print("O", out["pmlr_appendix_O_backbones"], out["pmlr_appendix_O_common_denominator_le_1100"])
print("t7", out["table7_counts"], "t6", out["table6_counts"]); print("file vs paper", out["file_vs_paper_table2"])

# --- 범주별 에이전트 gray-box 정확도(세 개발자 합침, 요구 사항 범주는 판정 파일의 category) ---
cats = {}
for i, r in enumerate(rows):
    cats.setdefault(r["category"], []).append(i)
H3 = {d: arr(d + "_human") for d in DEV}; A3 = {d: arr(d + "_agent_gray") for d in DEV}
cat_out = {}
for c, ids in cats.items():
    ids = np.array(ids)
    h = np.concatenate([H3[d][ids] for d in DEV]); a = np.concatenate([A3[d][ids] for d in DEV])
    st = stats(h, a)
    cat_out[c] = dict(n_req=len(ids), n_judgments=int(len(h)), human_pos_rate=float(h.mean()), acc=st["acc"], acc_wilson=wilson(st["tp"] + st["tn"], len(h)),
                      all_fail_floor=float(1 - h.mean()), sens=st["sens"], spec=st["spec"], J=st["J"], fp=st["fp"], fn=st["fn"])
out["by_category_pooled_agent_gray"] = cat_out
for c, v in sorted(cat_out.items(), key=lambda kv: -kv[1]["n_req"]):
    print("CAT", c, v["n_req"], "acc", round(100 * v["acc"], 1), "floor", round(100 * v["all_fail_floor"], 1), "sens", round(v["sens"], 2) if v["sens"] == v["sens"] else None, "spec", round(v["spec"], 2) if v["spec"] == v["spec"] else None, "J", round(v["J"], 2) if v["J"] == v["J"] else None, "fp/fn", v["fp"], v["fn"])

json.dump(out, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)

# 요약 출력
print("n judged", n, "released", out["n_released_instance_reqs"], "tasks", len(tasks))
for d in DEV:
    r = res[d]
    print(d, "human I/D/solve", [round(100 * r["human"][k], 2) for k in ("I", "D", "solve")], "paper", r["human"]["paper_I_D_solve"])
    g = r["agent_gray"]
    print("  agent I/D/solve", [round(100 * g[k], 2) for k in ("I", "D", "solve")], "paper", g["paper_I_D_solve_align"],
          "acc", round(100 * g["acc"], 2), "tp/fp/fn/tn", g["tp"], g["fp"], g["fn"], g["tn"], "sens", round(g["sens"], 3), "spec", round(g["spec"], 3), "J", round(g["J"], 3), "kappa", round(g["kappa"], 3))
    print("  floor all-fail", round(100 * r["floors"]["all_fail"], 2), "acc-floor", round(100 * g["acc_minus_all_fail"], 2), "boot gap", [round(100 * x, 1) for x in r["cluster_boot"]["acc_minus_all_fail"]],
          "J boot", [round(x, 2) for x in r["cluster_boot"]["J"]], "mcnemar", r["vs_all_fail"])
    print("  blocked", r["blocked_by_unmet_prereq"])
print("pooled", {k: out["pooled"][k] for k in ("n", "acc", "sens", "spec", "J", "kappa", "human_pos_rate", "acc_wilson", "acc_boot", "J_boot", "gap_boot", "design_effect")})
print("cost", out["cost"]); print("table1", out["table1"])
bad = [(k, d) for k, v in tab.items() for d, x in v.items() if not x["integral_366"]]
print("not integral at 366:", bad)
print("not integral at 365:", [(k, d) for k, v in tab.items() for d, x in v.items() if abs(x["pct_365_check"] - x["paper_pct"]) > 0.011])
print("floor", out["all_fail_floor_pct"])
print("detectable diff pp", out["detectable_diff_pp_two_independent_judges_rough"])
