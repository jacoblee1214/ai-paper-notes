"""paper/paper.txt(pdftotext -layout)에서 표 2–12의 숫자 칸을 읽어 tables_parsed.json으로 저장한다.

표는 열이 많아 손으로 옮기면 오타가 나기 쉬우므로 텍스트에서 파싱하고, 행·열 개수를 검사한다.
paper.txt가 필요하다: curl -L -o paper.pdf https://arxiv.org/pdf/2511.21631v2 && pdftotext -layout paper.pdf paper.txt
실행: python3 analysis/parse_tables.py [paper.txt 경로]
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "paper" / "paper.txt"
OUT = HERE / "tables_parsed.json"
txt = SRC.read_text(encoding="utf-8").splitlines()

NUM = re.compile(r"^-?\d+(\.\d+)?[∗*+]?$")


def region(start_pat, end_pat):
    s = next(i for i, l in enumerate(txt) if re.search(start_pat, l))
    e = next(i for i, l in enumerate(txt) if i > s and re.search(end_pat, l))
    return txt[s:e]


def parse_rows(lines, ncols):
    """한 줄에서 끝쪽 ncols개 숫자(또는 '-')를 열 값으로, 그 앞 마지막 비숫자 조각을 행 이름으로."""
    rows = []
    numpat = r"(?:-?\d+(?:\.\d+)?[∗*+]?|-)"
    tail = re.compile(r"^(.*?)\s+(" + numpat + r"(?:\s+" + numpat + r")*)$")
    for l in lines:
        l = l.replace("(high)", "")  # 표 6의 o3 칸(83.3(high))
        toks = [t for t in re.split(r"\s{2,}", l.strip()) if t]
        flat = []
        for t in toks:
            parts = t.split(" ")
            if all(NUM.match(p) or p == "-" for p in parts):
                flat.extend(parts)
                continue
            m = tail.match(t)
            if m:  # "DeepStack 76.0" 처럼 이름과 첫 숫자가 한 칸 공백으로 붙은 경우
                flat.append(m.group(1))
                flat.extend(m.group(2).split())
            else:
                flat.append(t)
        k = 0
        while k < len(flat) and (NUM.match(flat[-1 - k]) or flat[-1 - k] == "-"):
            k += 1
        if k < ncols or k == len(flat):
            continue
        vals = flat[len(flat) - k: len(flat) - k + ncols] if k > ncols else flat[len(flat) - ncols:]
        name = flat[len(flat) - k - 1]
        rows.append((name, vals))
    return rows


def to_num(v):
    star = v.endswith("∗") or v.endswith("*")
    tool = v.endswith("+")
    v2 = v.rstrip("∗*+")
    return (None if v2 == "-" else float(v2)), star, tool


tables = {}
T2 = region(r"^\s*Table 2: Performance", r"^\s*Table 3: Performance")
T3 = region(r"^\s*Table 3: Performance", r"^\s*Figure 2: Multilingual")
T4 = region(r"^\s*Table 4: Performance", r"ODinW-13, we adopt")
for key, lines, n in [("table2", T2, 8), ("table3", T3, 8), ("table4", T4, 8)]:
    rows = parse_rows(lines, n)
    d = {}
    for name, vals in rows:
        nv = [to_num(v) for v in vals]
        d[name] = {"v": [a for a, _, _ in nv], "star": [s for _, s, _ in nv], "tool": [t for _, _, t in nv]}
    tables[key] = d

# 텍스트 중심 표 5–10
specs = {
    "table5": (r"^\s*Table 5: Comparison", r"^\s*Evaluation Settings|^\s*Table 6", 4),
    "table6": (r"^\s*Table 6: Comparison", r"^\s*Table 7: Comparison", 4),
    "table7": (r"^\s*Table 7: Comparison", r"^\s*Qwen3-VL-8B / 4B / 2B", 5),
    "table8": (r"^\s*Table 8: Comparison", r"^\s*Table 9: Comparison", 5),
    "table9": (r"^\s*Table 9: Comparison", r"the efficacy of our Strong-to-Weak", 7),
    "table10": (r"^\s*Table 10: Comparison", r"^5\.12\s+Ablation", 7),
}
for key, (a, b, n) in specs.items():
    lines = region(a, b)
    rows = parse_rows(lines, n)
    tables[key] = {name: [to_num(v)[0] for v in vals] for name, vals in rows}

# 표 11, 12 (열 수가 다름)
T11 = region(r"^\s*Table 11: Ablation", r"^5\.12\.2")
rows = parse_rows(T11, 12)
tables["table11"] = {name: [to_num(v)[0] for v in vals] for name, vals in rows}
T12 = region(r"^\s*Table 12: Ablation", r"^\s*Within Training Context")
rows = parse_rows(T12, 12)
tables["table12"] = {name: [to_num(v)[0] for v in vals] for name, vals in rows}

OUT.write_text(json.dumps(tables, ensure_ascii=False, indent=1))
for k, v in tables.items():
    print(k, len(v), "rows;", list(v)[:3], "...", list(v)[-2:])
