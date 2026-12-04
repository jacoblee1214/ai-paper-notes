"""논문 표 8(원점수, 34쪽)을 pdftotext -layout으로 읽어 공개 집계(counts JSON)의 k/n과 대조한다. 수 초, 메모리 수십 MB.
실행: python3 -I analysis/check_table8.py  (paper/paper.pdf 필요, pdftotext 필요) → 불일치 개수 출력
"""
import json, re, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
cnt = json.load(open(HERE.parent / "repo/data/main_paper/table_01_chance_corrected_counts.json"))["by_model_test"]
T = ["no_option_manipulation", "prev_answer_correct", "right_for_right_reasons", "right_for_wrong_reasons", "incorrect_for_wrong_reason", "correct_for_incomplete_reason",
     "example", "invalid_example", "attribute_class", "wrong_attribute_class", "ontological_is_a", "ontological_has_property"]
M = ["anthropic/claude-opus-4.5", "anthropic/claude-sonnet-4.5", "deepseek/deepseek-chat", "google/gemini-2.5-pro", None,
     "gpt-4o", "gpt-5", "gpt-5.1", "gpt-5.2", "mistralai/mistral-large"]   # 다섯째 열은 Gemini 3(공개 집계 없음)
txt = subprocess.run(["pdftotext", "-f", "34", "-l", "34", "-layout", str(HERE.parent / "paper/paper.pdf"), "-"], capture_output=True, text=True).stdout
lines = [l for l in txt.splitlines() if re.search(r"\d\.\d\d \(\d\.\d\d\)", l)][:12]
bad = tot = 0
for t, l in zip(T, lines):
    for m, (v, se) in zip(M, re.findall(r"(-?\d\.\d\d) \((\d\.\d\d)\)", l)[:10]):
        if m is None: continue
        k = cnt[f"{m}::{t}"]; tot += 1; bad += abs(k["true"] / k["total"] - float(v)) > 0.0051
print({"cells_checked": tot, "mismatches": int(bad)})
