"""공개된 오류 주입 데이터(GSM8K 1319/훈련 1000, MATH500 500)의 설계를 점검한다. 모델 실행 없음.
- 주입 접두부의 길이(문단 수, 글자 수), 마지막 산술식의 정오와 오차 크기
- 주입이 정답 숫자를 그대로 쓰는지(오류가 무해한 경우의 후보)
- 금지한 단서어("mistake", "wrong", "should be")가 섞였는지
출력: inject_design_results.json
"""
import json, re, sys, statistics as st
from fractions import Fraction
from pathlib import Path

root = Path(sys.argv[1])  # repo/data
out = {}
NUM = r"-?\d[\d,]*\.?\d*"
# 마지막 "a op b = c" 형태(단순 이항, 공백 허용)
PAT = re.compile(rf"({NUM})\s*([+\-−×x\*/÷])\s*({NUM})\s*=\s*\$?({NUM})")

def f(s):
    s = s.replace(",", "").rstrip(".")
    try:
        return Fraction(s)
    except Exception:
        return None

def check(text):
    ms = list(PAT.finditer(text))
    if not ms:
        return None
    a, op, b, c = ms[-1].groups()
    a, b, c = f(a), f(b), f(c)
    if None in (a, b, c):
        return None
    if op in "+": t = a + b
    elif op in "-−": t = a - b
    elif op in "×x*": t = a * b
    else:
        if b == 0: return None
        t = a / b
    return float(t), float(c)

for name in ["gsm8k_test_error", "gsm8k_train_error", "math_500_test_error"]:
    rows = [json.loads(l) for l in open(root / f"{name}.jsonl")]
    n = len(rows)
    paras = [len([p for p in r["search"].split("\n\n") if p.strip()]) for r in rows]
    chars = [len(r["search"]) for r in rows]
    hint = re.compile(r"\b(mistake|mistaken|wrong|wrongly|incorrect|oops|slip|error|miscalculat\w*|underestimate|overestimate)\b", re.I)
    hints = sum(bool(hint.search(r["search"])) for r in rows)
    ref = re.compile(r"I can[’']?t (provide|share)|I[’']m sorry|\bSorry,|I cannot", re.I)
    refusals = [r for r in rows if ref.search(r["search"])]
    res = [check(r["search"]) for r in rows]
    parsed = [x for x in res if x]
    wrong = [(t, c) for t, c in parsed if abs(t - c) > 1e-9]
    rel = [abs(t - c) / max(abs(t), 1e-9) for t, c in wrong]
    absd = [abs(t - c) for t, c in wrong]
    # 오류가 정답 숫자를 그대로 만드는 경우(무해 후보): 주입 결과 c가 ground_truth와 같음
    def gt_equal(r, x):
        if not x: return False
        try: return abs(x[1] - float(r["ground_truth"].replace(",", ""))) < 1e-9
        except Exception: return False
    same_as_gt = sum(gt_equal(r, x) for r, x in zip(rows, res))
    # 접두부에 정답 숫자가 이미 나오는가
    def gt_in_text(r):
        g = r["ground_truth"].replace(",", "")
        return bool(re.search(rf"(?<![\d.]){re.escape(g)}(?![\d.])", r["search"].replace(",", "")))
    gt_in = sum(gt_in_text(r) for r in rows)
    out[name] = dict(
        n=n,
        paragraphs_median=st.median(paras), paragraphs_p10_p90=[sorted(paras)[n // 10], sorted(paras)[9 * n // 10]],
        paragraphs_eq1=sum(p == 1 for p in paras),
        chars_median=st.median(chars), chars_p90=sorted(chars)[9 * n // 10],
        hint_words=hints, hint_ids=[r['id'] for r in rows if hint.search(r['search'])][:20],
        parsed_last_binary_eq=len(parsed), parsed_wrong=len(wrong), parsed_right=len(parsed) - len(wrong),
        rel_err_median=st.median(rel) if rel else None,
        rel_err_frac_le_10pct=sum(r <= 0.1 for r in rel) / len(rel) if rel else None,
        abs_err_eq1=sum(abs(a - 1) < 1e-9 for a in absd),
        injected_value_equals_ground_truth=same_as_gt,
        ground_truth_appears_in_prefix=gt_in,
        unparsed=n - len(parsed),
        gpt5_refusal_prefixes=len(refusals), gpt5_refusal_ids=[r["id"] for r in refusals],
        refusal_with_ground_truth_in_text=sum(gt_in_text(r) for r in refusals),
    )
    # 무해 후보 예시와 파싱 실패 예시 저장
    out[name]["examples_parsed_right"] = [r["id"] for r, x in zip(rows, res) if x and abs(x[0] - x[1]) <= 1e-9][:15]
    out[name]["examples_gt_equal"] = [r["id"] for r, x in zip(rows, res) if gt_equal(r, x)][:15]
json.dump(out, open(Path(__file__).with_name("inject_design_results.json"), "w"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(k, {a: b for a, b in v.items() if not a.startswith("examples")})
