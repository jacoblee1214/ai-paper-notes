"""관문(prerequisite gate)이 모델마다 다른 질문 부분집합을 남기는 정도와, 공통 질문만으로 다시 본 모델 간 순위 (수 초, 메모리 수십 MB).

입력: data/instances.csv (analysis/extract_instances.py)
출력: analysis/gate_audit_results.json
실행: python3 -I analysis/gate_audit.py
"""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE.parent / "data/instances.csv")))
T12 = ["no_option_manipulation", "prev_answer_correct", "right_for_right_reasons", "right_for_wrong_reasons", "incorrect_for_wrong_reason", "correct_for_incomplete_reason",
       "example", "invalid_example", "attribute_class", "wrong_attribute_class", "ontological_is_a", "ontological_has_property"]
P0 = {t: .5 for t in T12}; P0["no_option_manipulation"] = .2; P0["prev_answer_correct"] = .25
R = {}
bench = [r for r in rows if not r["test"]]   # 질문x모델 기록
allslots = sorted({r["slot_id"] for r in rows})
R["n_slots_all"] = len(allslots)
per_model = defaultdict(lambda: Counter())
for r in bench:
    per_model[r["model"]]["n_question_records"] += 1
    if r["prereq"]:
        for x in r["prereq"].split("|"): per_model[r["model"]][x] += 1
    if r["bench_correct"] == "False": per_model[r["model"]]["bench_incorrect"] += 1
R["gate_counts_by_model_question_records"] = {m: dict(c) for m, c in per_model.items()}
sc = [r for r in rows if r["test"] in T12 and r["include"] == "True" and r["final"] in ("True", "False")]
slots_m = defaultdict(set)
for r in sc: slots_m[r["model"]].add(r["slot_id"])
R["n_slots_with_scored_instance_by_model"] = {m: len(v) for m, v in slots_m.items()}
R["n_scored_by_model"] = dict(Counter(r["model"] for r in sc))
# 공통 질문: 모든 모델이 점수를 가진 질문
common = set.intersection(*slots_m.values())
R["slots_common_to_all_9_models"] = len(common)
# 검사별로 모든 모델이 점수를 가진 (질문,검사) 쌍
cell = defaultdict(lambda: defaultdict(list))
for r in sc: cell[(r["slot_id"], r["test"])][r["model"]].append(1.0 if r["final"] == "True" else 0.0)
models = sorted(slots_m)
full = [k for k, v in cell.items() if len(v) == len(models)]
R["slot_test_pairs_scored_by_all_models"] = len(full); R["slot_test_pairs_any"] = len(cell)
# 완전 사례 (질문,검사) 쌍만으로 모델별 p*
S = defaultdict(lambda: defaultdict(list))
for k in full:
    for m, v in cell[k].items(): S[m][k[1]].extend(v)
tests_ok = [t for t in T12 if all(len(S[m][t]) > 0 for m in models)]
comp = {m: float(np.mean([(np.mean(S[m][t]) - P0[t]) / (1 - P0[t]) for t in tests_ok])) for m in models}
full_s = defaultdict(lambda: defaultdict(list))
for r in sc: full_s[r["model"]][r["test"]].append(1.0 if r["final"] == "True" else 0.0)
orig = {m: float(np.mean([(np.mean(full_s[m][t]) - P0[t]) / (1 - P0[t]) for t in T12])) for m in models}
R["complete_case"] = {"tests_with_all_models": len(tests_ok), "n_pairs_per_model": {m: sum(len(S[m][t]) for t in tests_ok) for m in models},
                      "pstar_complete_case": {m.split('/')[-1]: round(v, 3) for m, v in comp.items()}, "pstar_all_scored": {m.split('/')[-1]: round(v, 3) for m, v in orig.items()},
                      "spearman_rank_orig_vs_complete": float(stats.spearmanr([orig[m] for m in models], [comp[m] for m in models])[0])}
(HERE / "gate_audit_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False)[:5000])
