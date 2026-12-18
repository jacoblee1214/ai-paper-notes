"""논문 PDF 텍스트(paper/paper.txt, pdftotext -layout)에서 표 1, 2, 7, 8, 10, 11을 읽어 tables.json으로 저장한다.

표의 행 순서는 논문과 같다(20개 평가 기준). 숫자 개수가 맞지 않으면 중단한다.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TXT = (HERE.parent / "paper" / "paper.txt").read_text(encoding="utf-8").split("\n")

CRITERIA = (
    [("SummEval", c) for c in ["Relevance", "Consistency", "Fluency", "Coherence"]]
    + [("TopicalChat", c) for c in ["Understandability", "Naturalness", "Coherence", "Engagingness", "Groundedness"]]
    + [("HelpSteer-2", c) for c in ["Helpfulness", "Correctness", "Coherence", "Complexity", "Verbosity"]]
    + [("VIEScore", c) for c in ["CIG-SC", "CIG-PQ", "MIE-SC", "MIE-PQ", "TIE-SC", "TIE-PQ"]]
)
JUDGES = ["Gemini-2.5", "GPT-4o", "GPT-4o-mini", "Qwen3-30b", "Qwen3-235b", "Llama-4-m", "Llama-4-s"]
NUM = re.compile(r"-?\d+\.\d+")


def find(title_prefix, start=0):
    for i in range(start, len(TXT)):
        if TXT[i].strip().startswith(title_prefix):
            return i
    raise SystemExit("not found: " + title_prefix)


def rows(i0, i1, n, pattern=NUM, tail=True):
    out = []
    for line in TXT[i0:i1]:
        nums = pattern.findall(line)
        if len(nums) >= n:
            out.append([float(x) for x in (nums[-n:] if tail else nums[:n])])
    return out


def pair_table(i0, i1):
    r = rows(i0, i1, 14)
    assert len(r) == 20, len(r)
    return {f"{b}|{c}": {j: [row[2 * k], row[2 * k + 1]] for k, j in enumerate(JUDGES)}
            for (b, c), row in zip(CRITERIA, r)}


def single_table(i0, i1, pat=NUM):
    r = rows(i0, i1, 7, pat)
    assert len(r) == 20, len(r)
    return {f"{b}|{c}": dict(zip(JUDGES, row)) for (b, c), row in zip(CRITERIA, r)}


t1 = find("Table 1. Phase 1")
t2 = find("Table 2. Phase 2")
t3 = find("Table 3. Ablation")
t7 = find("Table 7. McDonald")
t8 = find("Table 8. Pearson")
t9 = find("Table 9. Human alignment")
t10 = find("Table 10. Phase 1")
t11 = find("Table 11. Kruskal")

out = {
    "T1_CV_rho": pair_table(t1, t1 + 40),
    "T2_thetaratio_DW": pair_table(t2, t2 + 40),
    "T7_omega": single_table(t7, t7 + 40),
    "T8_pearson": single_table(t8, t9, re.compile(r"-?\d+\.\d+")),
}
# 표 10: "0.25±0.002 0.91±0.0001" 형식. 앞 3개 모델 블록과 뒤 4개 모델 블록으로 나뉨
PM = re.compile(r"(-?\d+\.\d+)±(\d+\.\d+)")
blk1 = [[(float(a), float(b)) for a, b in PM.findall(l)] for l in TXT[t10:t10 + 40]]
blk1 = [x for x in blk1 if len(x) == 8]
j2 = find("Qwen3-235b", t10 + 5)
blk2 = [[(float(a), float(b)) for a, b in PM.findall(l)] for l in TXT[j2:j2 + 40]]
blk2 = [x for x in blk2 if len(x) == 6]
assert len(blk1) == 20 and len(blk2) == 20, (len(blk1), len(blk2))
t10d = {}
for (b, c), r1, r2 in zip(CRITERIA, blk1, blk2):
    vals = r1 + r2  # CV, rho 쌍이 모델 순서대로
    t10d[f"{b}|{c}"] = {j: {"CV": vals[2 * k][0], "CV_se": vals[2 * k][1], "rho": vals[2 * k + 1][0],
                           "rho_se": vals[2 * k + 1][1]} for k, j in enumerate(JUDGES)}
out["T10_bootstrap"] = t10d
H = []
for line in TXT[t11:t11 + 40]:
    nums = re.findall(r"(\d+\.\d)\s+\*\*\*", line)
    if len(nums) == 2:
        H.append([float(x) for x in nums])
assert len(H) == 20, len(H)
out["T11_KW_H"] = {f"{b}|{c}": {"CV": h[0], "rho": h[1]} for (b, c), h in zip(CRITERIA, H)}
# 표 3(TopicalChat 절제): 19행 = 상세 5, 상세+CoT 5, Likert 5 3, Likert 7 3, 상세+CoT+Likert 5 3
t3r = rows(t3, t3 + 40, 14)
assert len(t3r) == 19, len(t3r)
COND = ([("detail", c) for c in ["Understandability", "Naturalness", "Coherence", "Engagingness", "Groundedness"]]
        + [("detail_cot", c) for c in ["Understandability", "Naturalness", "Coherence", "Engagingness", "Groundedness"]]
        + [("likert5", c) for c in ["Naturalness", "Coherence", "Engagingness"]]
        + [("likert7", c) for c in ["Naturalness", "Coherence", "Engagingness"]]
        + [("detail_cot_likert5", c) for c in ["Naturalness", "Coherence", "Engagingness"]])
out["T3_ablation"] = {f"{k}|{c}": {j: [row[2 * i], row[2 * i + 1]] for i, j in enumerate(JUDGES)} for (k, c), row in zip(COND, t3r)}
(HERE / "tables.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved tables.json", {k: len(v) for k, v in out.items()})
