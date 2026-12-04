"""ReAct (arXiv:2210.03629v3) 표 재계산과 표본 오차 검정. 모델 호출이나 실험은 하지 않는다.
사용: python3 -I analysis/verify_tables.py   -> analysis/verify_tables_results.json
읽는 것: 논문 표의 숫자(아래에 옮겨 둠), analysis/fig_values.json, 공식 저장소 repo/data (있을 때만).
"""
import json
import math
import random
from collections import Counter
from itertools import product
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = {}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def grim(pct, n, dec=1):
    """pct(소수 dec 자리 %)가 정수 k/n 의 반올림으로 나올 수 있는가."""
    return any(round(100 * k / n, dec) == round(pct, dec) for k in range(max(0, int(n * pct / 100) - 1), min(n, int(n * pct / 100) + 2) + 1))


def z_unpaired(p1, p2, n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return (p1 - p2) / se


def q_star(d, n):
    """짝지은 McNemar 근사에서 p<0.05 가 되려면 불일치 비율이 이 값 이하여야 한다 (|b-c| = d n, z=(b-c)/sqrt(b+c))."""
    return n * d * d / (1.96 ** 2)


def q_phi(p1, p2, phi):
    cov = phi * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    return p1 + p2 - 2 * (p1 * p2 + cov)


def paired_z(d, n, q):
    return d * math.sqrt(n / q)


# ------------------------------------------------------------------ 1. 표 1
T1 = {
    "hotpotqa_em": {"Standard": 28.7, "CoT": 29.4, "CoT-SC": 33.4, "Act": 25.7, "ReAct": 27.4, "CoT-SC->ReAct": 34.2, "ReAct->CoT-SC": 35.1},
    "fever_acc": {"Standard": 57.1, "CoT": 56.3, "CoT-SC": 60.4, "Act": 58.9, "ReAct": 60.9, "CoT-SC->ReAct": 64.6, "ReAct->CoT-SC": 62.0},
}
GREEDY = ["Standard", "CoT", "Act", "ReAct"]
r1 = {"grim": {}, "n_candidates_le_1000": {}}
for task, rows in T1.items():
    for n in (500, 1000, 7405, 9999):
        r1["grim"][f"{task}@n={n}"] = {m: grim(v, n) for m, v in rows.items()}
    ok = [n for n in range(100, 1001) if all(grim(rows[m], n) for m in GREEDY)]
    ok_all = [n for n in range(100, 1001) if all(grim(v, n) for v in rows.values())]
    r1["n_candidates_le_1000"][task] = {"greedy_rows_only": ok, "all_rows": ok_all}

comps = [
    ("hotpotqa_em", "ReAct", "CoT"), ("hotpotqa_em", "ReAct", "Act"), ("hotpotqa_em", "CoT-SC->ReAct", "CoT-SC"),
    ("hotpotqa_em", "ReAct->CoT-SC", "CoT-SC"), ("hotpotqa_em", "ReAct->CoT-SC", "CoT"), ("hotpotqa_em", "ReAct->CoT-SC", "ReAct"),
    ("fever_acc", "ReAct", "CoT"), ("fever_acc", "ReAct", "Act"), ("fever_acc", "CoT-SC->ReAct", "CoT-SC"),
    ("fever_acc", "ReAct->CoT-SC", "CoT-SC"), ("fever_acc", "CoT-SC->ReAct", "ReAct"),
]
N_OPTS = {"hotpotqa_em": [500, 7405], "fever_acc": [500, 9999]}
r1["comparisons"] = []
for task, a, b in comps:
    pa, pb = T1[task][a] / 100, T1[task][b] / 100
    d = pa - pb
    row = {"task": task, "a": a, "b": b, "diff_pp": round(100 * d, 1), "by_n": {}}
    for n in N_OPTS[task]:
        e = {"wilson_a": wilson(round(pa * n), n), "wilson_b": wilson(round(pb * n), n),
             "z_unpaired": round(z_unpaired(pa, pb, n), 2),
             "q_star_max_discordance_for_p05": round(q_star(d, n), 3), "q_min": round(abs(d), 3)}
        e["q_phi"] = {str(phi): round(q_phi(pa, pb, phi), 3) for phi in (0.3, 0.5, 0.7)}
        e["z_paired_at_phi"] = {str(phi): round(paired_z(d, n, max(q_phi(pa, pb, phi), abs(d))), 2) for phi in (0.3, 0.5, 0.7)}
        row["by_n"][str(n)] = e
    r1["comparisons"].append(row)
# 그림 2의 FEVER CoT 선(59.3)과 표 1(56.3)이 다르다
fv = json.loads((ROOT / "analysis" / "fig_values.json").read_text())
f2 = fv["fig2_page5"]
r1["fig2_vs_table1"] = {
    "fever_cot_fig2": f2["fever_acc"]["curves"]["cot"][0]["value"], "fever_cot_table1": 56.3,
    "fever_cotsc21_fig2": f2["fever_acc"]["curves"]["cotsc"][-1]["value"], "fever_cotsc_table1": 60.4,
    "hotpot_cot_fig2": f2["hotpotqa_em"]["curves"]["cot"][0]["value"], "hotpot_cotsc21_fig2": f2["hotpotqa_em"]["curves"]["cotsc"][-1]["value"],
}
# ReAct 대 CoT 의 FEVER 차이(그림 값 기준)
d_fig = 0.609 - f2["fever_acc"]["curves"]["cot"][0]["value"] / 100
r1["fever_react_vs_cot_fig2_diff_pp"] = round(100 * d_fig, 1)
# 결합 방식이 CoT-SC(21)에 닿는 최소 표본 수
reach = {}
for task, key in (("hotpotqa_em", "hotpotqa_em"), ("fever_acc", "fever_acc")):
    tgt = f2[key]["curves"]["cotsc"][-1]["value"]
    for name in ("cotsc_to_react", "react_to_cotsc"):
        pts = f2[key]["curves"][name]
        first = next((p["n_trials"] for p in pts if p["value"] >= tgt - 1e-9), None)
        reach[f"{task}:{name}"] = {"target_cotsc21": tgt, "first_n_at_or_above": first, "value_at_n1": pts[0]["value"],
                                   "curve": [(p["n_trials"], p["value"]) for p in pts]}
    reach[f"{task}:cotsc_curve"] = [(p["n_trials"], p["value"]) for p in f2[key]["curves"]["cotsc"]]
r1["reach_cotsc21"] = reach
OUT["table1"] = r1

# ------------------------------------------------------------------ 2. 표 2 (사람 분류, 각 50개)
fisher = {}


def fe(a, b, n=50):
    return round(stats.fisher_exact([[a, n - a], [b, n - b]])[1], 4)


# 정수 개수로 환산 (50개 기준). ReAct 실패 칸은 50개로 환산되지 않아 따로 점검
cot_fail = {"reasoning": 8, "hallucination": 28, "label": 14}
react_succ_fp, cot_succ_fp = 3, 7
fisher["false_positive_6pct_vs_14pct"] = {"counts": [3, 7], "fisher_p": fe(3, 7), "wilson": [wilson(3, 50), wilson(7, 50)]}
fisher["hallucination_in_failures_0_vs_28"] = {"counts": [0, 28], "fisher_p": fe(0, 28), "wilson_cot": wilson(28, 50)}
# ReAct 실패 47/23/0/29 (합 99)는 n=50 이 아니다: 맞는 n 찾기
pcts = [47, 23, 0, 29]
fits = []
for n in range(10, 201):
    ks = []
    for p in pcts:
        c = [k for k in range(n + 1) if round(100 * k / n) == p]
        ks.append(c)
    if all(ks):
        # 합이 n 이 될 수 있는 조합 (범주가 서로 배타적이라면)
        combos = [t for t in product(*ks) if sum(t) == n]
        fits.append({"n": n, "n_exclusive_combos": len(combos), "example": combos[0] if combos else None})
r2 = {"react_failure_pct_sum": sum(pcts), "cot_failure_pct_sum": 16 + 56 + 28,
      "n50_multiple_of_2pct": {str(p): (p % 2 == 0) for p in pcts},
      "n_fits_up_to_200_exclusive": [f for f in fits if f["n_exclusive_combos"]][:12], "fisher": fisher}
# 라벨 모호성 보정 정확도 (거칠게: 실패의 라벨 모호성 비율을 모두 정답으로 보면)
for name, em, fp, lab in (("ReAct", 27.4, 0.06, 0.29), ("CoT", 29.4, 0.14, 0.28)):
    adj = em * (1 - fp) + (100 - em) * lab
    lo = em * (1 - fp) + (100 - em) * wilson(round(lab * 50), 50)[0] / 100
    hi = em * (1 - fp) + (100 - em) * wilson(round(lab * 50), 50)[1] / 100
    r2.setdefault("label_adjusted_accuracy", {})[name] = {"em": em, "adjusted": round(adj, 1), "range_by_wilson_of_label_share": [round(lo, 1), round(hi, 1)]}
OUT["table2"] = r2

# ------------------------------------------------------------------ 3. 표 3 (ALFWorld)
TYPES = ["Pick", "Clean", "Heat", "Cool", "Look", "Pick2"]
ROWS3 = {
    "Act(best6)": [88, 42, 74, 67, 72, 41, 45], "ReAct(avg)": [65, 39, 83, 76, 55, 24, 57], "ReAct(best6)": [92, 58, 96, 86, 78, 41, 71],
    "ReAct-IM(avg)": [55, 59, 60, 55, 23, 24, 48], "ReAct-IM(best6)": [62, 68, 87, 57, 39, 33, 53],
    "BUTLERg(best8)": [33, 26, 70, 76, 17, 12, 22], "BUTLER(best8)": [46, 39, 74, 100, 22, 24, 37],
}
# 유형별 과제 수: 134 = 합. 최선 줄의 정수 비율과 맞는 n 을 찾는다
cands = {}
for i, t in enumerate(TYPES):
    best_rows = [v[i] for k, v in ROWS3.items() if "best" in k]
    cands[t] = [n for n in range(10, 41) if all(any(round(100 * k / n) == p for k in range(n + 1)) for p in best_rows)]
r3 = {"type_n_candidates_for_best_rows": cands}
counts = {"Pick": 24, "Clean": 31, "Heat": 23, "Cool": 21, "Look": 18, "Pick2": 17}
r3["assumed_type_counts"] = counts
r3["assumed_counts_sum"] = sum(counts.values())
r3["cells_not_integer_ratio"] = []
for k, v in ROWS3.items():
    if "avg" in k:
        continue
    for i, t in enumerate(TYPES):
        n = counts[t]
        if not any(round(100 * kk / n) == v[i] for kk in range(n + 1)):
            r3["cells_not_integer_ratio"].append({"row": k, "type": t, "value": v[i], "n": n})
r3["weighted_all_from_types"] = {}
for k, v in ROWS3.items():
    w = sum(v[i] * counts[t] for i, t in enumerate(TYPES)) / 134
    r3["weighted_all_from_types"][k] = {"reported_all": v[6], "weighted_from_type_cols": round(w, 1), "gap": round(w - v[6], 1)}
# 134 판에서 정수 환산
r3["all_as_games"] = {k: [round(v[6] * 134 / 100, 1), wilson(round(v[6] * 134 / 100), 134)] for k, v in ROWS3.items()}
tests = {}
for a, b in (("ReAct(best6)", "Act(best6)"), ("ReAct(best6)", "BUTLER(best8)"), ("ReAct(avg)", "Act(best6)"), ("ReAct(avg)", "BUTLER(best8)"), ("ReAct(best6)", "ReAct-IM(best6)"), ("ReAct(avg)", "ReAct-IM(avg)")):
    pa, pb = ROWS3[a][6] / 100, ROWS3[b][6] / 100
    ka, kb = round(pa * 134), round(pb * 134)
    tests[f"{a} vs {b}"] = {"diff_pp": round(100 * (pa - pb), 1), "z_unpaired": round(z_unpaired(pa, pb, 134), 2),
                            "fisher_p": round(stats.fisher_exact([[ka, 134 - ka], [kb, 134 - kb]])[1], 4)}
r3["tests_all"] = tests
r3["worst_react_vs_best_act"] = {"worst_react_trial_pct": 48, "best_act_pct": 45, "games_diff": round(0.48 * 134) - round(0.45 * 134),
                                 "z_unpaired": round(z_unpaired(0.48, 0.45, 134), 2)}
r3["sign_test_6_trials_all_react_better_two_sided_p"] = round(2 * 0.5 ** 6, 4)
# 유형별 ReAct vs IM (평균줄, 최선줄)
im = {}
for tag in ("best6", "avg"):
    a = ROWS3[f"ReAct({tag})"]
    b = ROWS3[f"ReAct-IM({tag})"]
    im[tag] = {"react_gt_im": [t for i, t in enumerate(TYPES) if a[i] > b[i]], "ties": [t for i, t in enumerate(TYPES) if a[i] == b[i]],
               "react_lt_im": [t for i, t in enumerate(TYPES) if a[i] < b[i]]}
r3["react_vs_im_by_type"] = im
# 유형별 Fisher (ReAct best6 대 IM best6)
pt = {}
for i, t in enumerate(TYPES):
    n = counts[t]
    ka = round(ROWS3["ReAct(best6)"][i] * n / 100)
    kb = round(ROWS3["ReAct-IM(best6)"][i] * n / 100)
    pt[t] = {"n": n, "k_react": ka, "k_im": kb, "fisher_p": round(stats.fisher_exact([[ka, n - ka], [kb, n - kb]])[1], 4)}
r3["per_type_react_vs_im_fisher"] = pt
# 상대 이득 환산: 평균 62%, 범위 33–90% 에서 Act 평균 추정
r3["implied_act_avg_if_mean_relative_gain_62pct"] = round(57.25 / 1.62, 1)

# 6개 프롬프트 결과의 퍼짐으로 best-of-6 선택 효과를 거칠게 가늠한다 (정규 가정, 6개 표본의 기대 범위 2.534 sigma, 기대 최댓값 1.267 sigma)
mean_, best_, worst_ = 57.25, 71.0, 48.0
sig = (best_ - worst_) / 2.534
r3["prompt_spread"] = {"react_mean": mean_, "best": best_, "worst": worst_, "sigma_from_range": round(sig, 1),
                       "expected_best_minus_mean_if_normal": round(1.267 * sig, 1), "observed_best_minus_mean": round(best_ - mean_, 1),
                       "sampling_se_134_games_at_57pct": round(100 * math.sqrt(0.57 * 0.43 / 134), 1),
                       "note": "같은 134 과제를 모든 프롬프트가 공유하므로 이 퍼짐은 과제 표집이 아니라 프롬프트 선택과 모델 변동"}
OUT["table3"] = r3

# ------------------------------------------------------------------ 4. 표 4 (WebShop, n=500)
T4 = {"Act": (62.3, 30.1), "ReAct": (66.6, 40.0), "IL": (59.9, 29.1), "IL+RL": (62.4, 28.7), "Human": (82.1, 59.6)}
r4 = {"sr_granularity_at_n500": {k: grim(v[1], 500) for k, v in T4.items()}}
r4["sr_wilson_n500"] = {k: wilson(round(v[1] * 5), 500) for k, v in T4.items() if grim(v[1], 500)}
r4["react_minus_best_prior_sr"] = round(40.0 - 30.1, 1), round(40.0 - 29.1, 1)
r4["tests"] = {}
for b in ("Act", "IL", "IL+RL"):
    pa, pb = 0.40, T4[b][1] / 100
    r4["tests"][f"ReAct vs {b}"] = {"diff_pp": round(100 * (pa - pb), 1), "z_unpaired": round(z_unpaired(pa, pb, 500), 2)}
OUT["table4"] = r4

# ------------------------------------------------------------------ 5. 그림 3 (미세조정)
f3 = fv["fig3_page7"]
r5 = {"values": f3, "tests_n500_and_dev": {}}
pairs = [("finetune.8b.react vs prompt.62b best", f3["finetune"]["8b"]["react"], max(f3["prompt"]["62b"].values())),
         ("finetune.62b.react vs prompt.540b best", f3["finetune"]["62b"]["react"], max(f3["prompt"]["540b"].values())),
         ("finetune.8b.react vs finetune.8b.act", f3["finetune"]["8b"]["react"], f3["finetune"]["8b"]["act"]),
         ("finetune.62b.react vs finetune.62b.act", f3["finetune"]["62b"]["react"], f3["finetune"]["62b"]["act"]),
         ("finetune.62b.react vs finetune.62b.cot", f3["finetune"]["62b"]["react"], f3["finetune"]["62b"]["cot"]),
         ("prompt.540b.react vs finetune.62b.react", f3["prompt"]["540b"]["react"], f3["finetune"]["62b"]["react"])]
for name, a, b in pairs:
    r5["tests_n500_and_dev"][name] = {"a": a, "b": b, "diff_pp": round(a - b, 1),
                                      "z_n500": round(z_unpaired(a / 100, b / 100, 500), 2), "z_n7405": round(z_unpaired(a / 100, b / 100, 7405), 2)}
OUT["fig3_finetune"] = r5

# ------------------------------------------------------------------ 6. 공식 저장소 데이터로 하위 표본 구성 (읽기만)
repo = ROOT / "repo" / "data"
r6 = {}
if (repo / "hotpot_dev_v1_simplified.json").exists():
    hp = json.load(open(repo / "hotpot_dev_v1_simplified.json"))
    idxs = list(range(7405))
    random.Random(233).shuffle(idxs)  # 공식 notebook 과 같은 호출
    sub = [hp[i] for i in idxs[:500]]

    def comp(L):
        c = Counter(x["type"] for x in L)
        yn = sum(1 for x in L if x["answer"].strip().lower() in ("yes", "no"))
        return {"n": len(L), "types": dict(c), "yes_no_share": round(yn / len(L), 3)}

    r6["hotpotqa"] = {"dev_n": len(hp), "full": comp(hp), "subset500_seed233": comp(sub), "first_5_indices": idxs[:5],
                      "wilson_half_width_at_27pct_n500": round((wilson(137, 500)[1] - wilson(137, 500)[0]) / 2, 1),
                      "wilson_half_width_at_27pct_n7405": round((wilson(round(.274 * 7405), 7405)[1] - wilson(round(.274 * 7405), 7405)[0]) / 2, 1)}
    # 같은 부분집합이 전체 평균에서 벗어나는 정도: 유형별 비율의 차이 검정
    ft = Counter(x["type"] for x in hp)
    st = Counter(x["type"] for x in sub)
    typ = sorted(ft)
    chi = stats.chisquare([st[t] for t in typ], [ft[t] * 500 / len(hp) for t in typ])
    r6["hotpotqa"]["type_chisq_subset_vs_full_p"] = round(float(chi.pvalue), 3)
if (repo / "paper_dev.jsonl").exists():
    fe_ = [json.loads(x) for x in open(repo / "paper_dev.jsonl")]
    idxs = list(range(7405))
    random.Random(233).shuffle(idxs)  # FEVER notebook 도 range(7405) 를 그대로 쓴다
    first = fe_[:7405]
    sub = [fe_[i] for i in idxs[:500]]
    r6["fever"] = {"paper_dev_n": len(fe_), "labels_full": dict(Counter(x["label"] for x in fe_)),
                   "pool_used_by_notebook_n": 7405, "pool_fraction": round(7405 / len(fe_), 3),
                   "labels_first7405": dict(Counter(x["label"] for x in first)), "labels_subset500": dict(Counter(x["label"] for x in sub)),
                   "chance_accuracy_pct": 33.3}
OUT["repo_subsets"] = r6


# ------------------------------------------------------------------ 7. 공식 notebook 에 저장된 실행 출력 (GPT-3 text-davinci-002, 읽기만)
nbp = ROOT / "repo" / "FEVER.ipynb"
r7 = {}
if nbp.exists():
    import ast

    d = json.load(open(nbp))
    txt = ""
    for c in d["cells"]:
        for o in c.get("outputs", []):
            t = o.get("text")
            if t:
                txt += "".join(t) if isinstance(t, list) else t
    infos = [ast.literal_eval(l.strip()) for l in txt.split("\n") if l.startswith("{'steps'")]
    conf = Counter((i["gt_answer"], i["answer"]) for i in infos)
    byl = {}
    for lab in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO"):
        n_ = sum(v for (g, a), v in conf.items() if g == lab)
        k_ = conf[(lab, lab)]
        byl[lab] = {"n": n_, "correct": k_, "recall_pct": round(100 * k_ / n_, 1), "wilson": wilson(k_, n_)}
    em_ = sum(i["em"] for i in infos)
    r7["fever_saved_run_gpt3"] = {"n": len(infos), "unique_idx": len({i["question_idx"] for i in infos}), "max_idx": max(i["question_idx"] for i in infos),
                                  "correct": em_, "acc_pct": round(100 * em_ / len(infos), 1), "wilson": wilson(em_, len(infos)),
                                  "recall_by_label": byl, "no_answer": sum(1 for i in infos if i["answer"] == ""),
                                  "steps_hist": dict(sorted(Counter(i["steps"] for i in infos).items())),
                                  "predicted_label_counts": dict(Counter(i["answer"] for i in infos)),
                                  "paper_fever_react_palm_table1": 60.9, "repo_readme_gpt3": 54, "repo_readme_palm_paper": 62.2}
OUT["repo_saved_outputs"] = r7

(ROOT / "analysis" / "verify_tables_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote verify_tables_results.json")
