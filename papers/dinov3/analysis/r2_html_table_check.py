"""R2: arXiv HTML(v1, LaTeXML 렌더)의 표 9, 15, 22, 23 칸을 읽어, 분석에서 "불일치"라 한 칸이 PDF 텍스트 추출 오류가 아니라 원문 표에 실제로 있는 값인지 확인한다.

입력은 폴더 `data/v1.html`(gitignore, `curl -L -o data/v1.html https://arxiv.org/html/2508.10104v1`). 표준 라이브러리만.
실행: python3 r2_html_table_check.py   (analysis/ 폴더에서)
"""
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = (HERE.parent / "data" / "v1.html").read_text(encoding="utf-8", errors="ignore")


def tables():
    out = {}
    for m in re.finditer(r"<figure[^>]*ltx_table.*?</figure>", T, flags=re.S):
        blk = m.group(0)
        cap = re.search(r"<figcaption.*?</figcaption>", blk, flags=re.S)
        cap = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", cap.group(0)))) if cap else ""
        num = re.match(r"Table (\d+)", cap)
        if not num:
            continue
        rows = []
        for tr in re.findall(r"<tr.*?</tr>", blk, flags=re.S):
            cells = [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c))).strip()
                     for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
            if cells:
                rows.append(cells)
        out[int(num.group(1))] = rows
    return out


def table9_flat():
    """표 9는 HTML에서 표 구조가 아니라 본문 흐름으로 렌더돼 있어, 캡션 뒤의 숫자열을 4개씩(Oxford-H, Paris-H, Met GAP, AmsterTime) 묶는다."""
    flat = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", T)))
    m = re.search(r"Table 9: Instance recognition benchmarks\. See Tab\. 23 for additional metrics\.(?: Oxford-H Paris-H Met \(GAP\) AmsterTime)?((?: \d+\.\d)+)", flat)
    nums = m.group(1).split() if m else []
    rows = [nums[i:i + 4] for i in range(0, len(nums), 4)]
    names = ["AM-RADIOv2.5", "SigLIP 2", "PEcore", "AIMv2", "EVA CLIP", "Franca", "DINOv2", "Web-DINO", "DINOv3"]
    return dict(zip(names, rows))


def main():
    tb = tables()
    res = {"tables_found": sorted(tb), "table_9_flat": table9_flat()}
    for n in (15, 22, 23):
        res[f"table_{n}"] = tb.get(n, [])
    (HERE / "r2_html_table_check_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("== Table 9 (flat)", res["table_9_flat"])
    for n in (15, 22, 23):
        print("== Table", n)
        for r in tb.get(n, []):
            print(" | ".join(r))


if __name__ == "__main__":
    main()
