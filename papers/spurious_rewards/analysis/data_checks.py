"""저자 저장소(repo/code/data)의 학습·평가 데이터로 하는 정적 점검. 모델 추론과 표본 추출은 없다.

1. 평가 집합 크기(MATH-500, AMC, AIME24, AIME25 문항 수)
2. 다수결(MV) 라벨 자료: 모델별 라벨 수, "틀린 라벨" 부분집합 크기, 라벨 정확도(= 1 - 틀린 라벨 수 / 라벨 수)와 id 대조
3. 학습 집합(DeepScaleR 40,315문항)과 MATH-500 사이의 정확 일치와 앞 60자 일치
결과는 data_checks_results.json. 실행: python -I analysis/data_checks.py (표준 라이브러리만, repo/가 있어야 함)
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
D = HERE.parent / "repo" / "code" / "data"


def load(p):
    return json.load(open(D / p))


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


out = {}
out["eval_sizes"] = {n: len(load(f"{n}/test.json")) for n in ("MATH-TTT", "AMC-TTT", "AIME-TTT", "AIME2025-TTT")}
gt = load("DeepScaleR/train.json")
out["deepscaler_train"] = len(gt)
gt_by_prompt = {}
for x in gt:
    gt_by_prompt.setdefault(norm(x["prompt"]), []).append(norm(str(x["answer"])))
out["deepscaler_unique_prompts"] = len(gt_by_prompt)
out["note_id_join"] = "MV 자료의 id는 DeepScaleR id와 다른 번호라서 id로 합치지 않고 정규화한 문제 글로 합친다"

models = ["qwen2.5_math_7b", "qwen2.5_math_1.5b", "qwen2.5_7b", "qwen2.5_1.5b", "olmo_2_1124_7b", "olmo_2_1124_7b_sft", "llama3.1_8b_instruct", "llama3.2_3b_instruct"]
rows = {}
for m in models:
    mv = load(f"DeepScaleR_mv_labeled_{m}/train.json")
    inc = load(f"DeepScaleR_mv_labeled_{m}_incorrect/train.json")
    mv_prompts = {norm(x["prompt"]) for x in mv}
    inc_prompts = {norm(x["prompt"]) for x in inc}
    mv_join = [x for x in mv if norm(x["prompt"]) in gt_by_prompt]
    mv_eq = sum(1 for x in mv_join if norm(str(x["answer"])) in gt_by_prompt[norm(x["prompt"])])
    inc_join = [x for x in inc if norm(x["prompt"]) in gt_by_prompt]
    inc_eq = sum(1 for x in inc_join if norm(str(x["answer"])) in gt_by_prompt[norm(x["prompt"])])
    rows[m] = {
        "n_mv_labeled": len(mv), "n_incorrect_subset": len(inc),
        "frac_incorrect_subset_of_mv": round(len(inc) / len(mv), 4), "label_accuracy_if_incorrect_subset_is_exactly_the_wrong_labels": round(1 - len(inc) / len(mv), 4),
        "mv_rows_joined_to_gt_by_prompt": len(mv_join), "mv_label_string_equals_gt": mv_eq,
        "mv_string_match_rate_lower_bound_of_accuracy": round(mv_eq / max(len(mv_join), 1), 4),
        "incorrect_prompts_in_mv_set": len(inc_prompts & mv_prompts),
        "incorrect_rows_joined": len(inc_join), "incorrect_rows_whose_label_string_equals_gt": inc_eq,
        "dropped_from_train": len(gt) - len(mv),
    }
out["mv_label_sets"] = rows

# 학습 집합과 MATH-500의 겹침
test = load("MATH-TTT/test.json")
tr_norm = {norm(x["prompt"]) for x in gt}
tr_pref = {norm(x["prompt"])[:60] for x in gt}
exact = sum(1 for x in test if norm(x["prompt"]) in tr_norm)
tr_pref100 = {norm(x["prompt"])[:100] for x in gt}
out["math500_exact_match_detail"] = [{"id": x.get("id"), "test_answer": x["answer"], "train_answers": gt_by_prompt[norm(x["prompt"])]} for x in test if norm(x["prompt"]) in tr_norm]
out["math500_first100chars_match"] = sum(1 for x in test if norm(x["prompt"])[:100] in tr_pref100)
pref = sum(1 for x in test if norm(x["prompt"])[:60] in tr_pref)
out["math500_vs_deepscaler_train"] = {"n_test": len(test), "exact_normalized_match": exact, "first60chars_match": pref}
for n in ("AMC-TTT", "AIME-TTT", "AIME2025-TTT"):
    t = load(f"{n}/test.json")
    out[f"{n}_vs_deepscaler_train"] = {"n_test": len(t), "exact_normalized_match": sum(1 for x in t if norm(x["prompt"]) in tr_norm), "first60chars_match": sum(1 for x in t if norm(x["prompt"])[:60] in tr_pref)}
# MATH-500 test.json과 train.json이 같은 자료인가(TTRL 방식)
trn = load("MATH-TTT/train.json")
out["MATH-TTT_train_equals_test"] = [x["prompt"] for x in trn] == [x["prompt"] for x in test]
(HERE / "data_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1)[:4500])
