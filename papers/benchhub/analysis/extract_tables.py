"""paper/paper.txt(pdftotext -layout)에서 표 7, 8, 17-23을 읽어 analysis/table_data.json으로 저장한다.

표 14, 15, 24와 본문 숫자(표 3-5 등)는 손으로 옮겨 recompute.py 안에 둔다(작은 표).
실행: python3 -I analysis/extract_tables.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TXT = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8").split("\n")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def find(prefix, start=0):
    for i in range(start, len(TXT)):
        if TXT[i].strip().startswith(prefix):
            return i
    raise KeyError(prefix)


def rows_between(a, b, ncol):
    """이름 + 정확히 ncol개 숫자로 끝나는 줄을 모은다. 숫자 없는 줄은 그룹 제목으로 기록한다."""
    out, group = [], None
    for l in TXT[a:b]:
        s = l.strip()
        if not s:
            continue
        toks = re.split(r"\s+", s)
        k = 0
        while k < len(toks) and NUM.fullmatch(toks[-1 - k] if k < len(toks) else ""):
            k += 1
        # 이름에 숫자가 들어가는 모델명(Qwen3-4B 등)은 정규식에 걸리지 않는다
        if k >= ncol:
            vals = [float(x) for x in toks[len(toks) - ncol:]]
            name = " ".join(toks[: len(toks) - ncol])
            if name == "AI":  # 'Tech.' 그룹 제목이 pdftotext에서 깨진다
                group = "Tech."
            out.append({"name": name, "group": group, "v": vals})
        elif k == 0 and len(toks) <= 4 and not s.endswith("."):
            group = s
    return out


def main():
    t17, t18, t19, t20, t21, t22, t23, t24 = (find(f"Table {n}:") for n in (17, 18, 19, 20, 21, 22, 23, 24))
    data = {}
    # 표 18은 17 바로 아래, 19 앞의 G.3 절 앞에서 끝난다
    g3 = find("G.3")
    data["t18_ko"] = rows_between(t18, g3, 11)
    data["t17_en"] = rows_between(t17, t18, 11)
    data["t19_en_fine"] = rows_between(t19, t20, 16)
    data["t20_ko_fine"] = rows_between(t20, t21, 15)
    data["t21_en_sampling"] = rows_between(t21, t22, 4)
    data["t22_ko_sampling"] = rows_between(t22, t23, 4)
    data["t23_custom"] = rows_between(t23, t24, 5)
    # 표 7, 8 (벤치마크 목록)
    a7, a8 = find("Table 7:"), find("Table 8:")
    t7, t8 = [], []
    for l in TXT[a7:a8]:
        p = [x for x in re.split(r"\s{2,}", l.strip()) if x]
        for i, x in enumerate(p):
            if i >= 2 and re.fullmatch(r"\d[\d,]*", x):
                t7.append({"name": p[0], "lang": p[i - 1], "n": int(x.replace(",", "")), "license": p[i + 1] if i + 1 < len(p) else ""})
                break
    lang = None
    for l in TXT[a8:a8 + 80]:
        s = l.strip()
        m = re.match(r"Language:\s*(\w+)", s)
        if m:
            lang = m.group(1)
            continue
        p = [x for x in re.split(r"\s{2,}", s) if x]
        for i, x in enumerate(p):
            if i >= 2 and re.fullmatch(r"\d[\d,]*", x) and lang:
                t8.append({"name": p[0], "lang": lang, "n": int(x.replace(",", "")), "license": p[i + 1] if i + 1 < len(p) else ""})
                break
    data["t7"], data["t8"] = t7, t8
    for k, v in data.items():
        print(k, len(v))
    (ROOT / "analysis" / "table_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
