"""Eagle 2 부록 B의 데이터 표(B-J) 합계와 본문 수치 대조.

paper/paper.pdf가 있으면 `pdftotext -layout`으로 표를 다시 읽어 data_rows.json을 만들고,
없으면 이미 만들어 둔 data_rows.json을 읽는다. 출력: data_results.json
"""
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = os.path.join(HERE, "data_rows.json")
OUT = os.path.join(HERE, "data_results.json")
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")

CATS = "General|Naive OCR|Counting|Grounding|Science|Math|Captioning|Knowledge|Chart|Table|OCR QA|Text-only"
PAT = re.compile(r"(?P<name>[A-Za-z0-9][\w\-\+/\.\(\)' ]*?)\s{2,}(?P<cat>" + CATS +
                 r")\s+(?P<a>[\d\.]+K?)(?:×(?P<ma>\d))?\s+(?P<b>[\d\.]+K?)(?:×(?P<mb>\d))?")


def val(s):
    return float(s[:-1]) * 1000 if s.endswith("K") else float(s)


def parse_pdf():
    txt = subprocess.run(["pdftotext", "-layout", "-f", "26", "-l", "28", PDF, "-"],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in txt.splitlines():
        for m in PAT.finditer(line):
            g = m.groupdict()
            rows.append({"name": g["name"].strip(), "cat": g["cat"], "s15": val(g["a"]), "s2": val(g["b"]),
                         "m15": int(g["ma"] or 1), "m2": int(g["mb"] or 1)})
    return rows


def main():
    if os.path.exists(PDF):
        rows = parse_pdf()
        with open(ROWS, "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=0)
    else:
        rows = json.load(open(ROWS))

    res = {"n_rows": len(rows)}
    agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for r in rows:
        g = agg[r["cat"]]
        g[0] += r["s15"]
        g[1] += r["s2"]
        g[2] += r["s15"] * r["m15"]
        g[3] += r["s2"] * r["m2"]
    tot = [sum(v[i] for v in agg.values()) for i in range(4)]
    res["by_category_M"] = {k: [round(x / 1e6, 3) for x in v] for k, v in agg.items()}
    res["total_M"] = {"s15_listed": round(tot[0] / 1e6, 3), "s2_listed": round(tot[1] / 1e6, 3),
                      "s15_with_repeats": round(tot[2] / 1e6, 3), "s2_with_repeats": round(tot[3] / 1e6, 3)}
    res["paper_totals_M"] = {"s15": 21.6, "s2": 4.6}
    res["gap_M"] = {"s15": round(21.6 - tot[2] / 1e6, 2), "s2": round(4.6 - tot[3] / 1e6, 2),
                    "s15_rel": round(1 - tot[2] / 1e6 / 21.6, 3), "s2_rel": round(1 - tot[3] / 1e6 / 4.6, 3)}

    # 텍스트 전용 비중(본문: 20% 이상으로 맞췄다고 함)
    res["text_only_share"] = {"s15": round(agg["Text-only"][2] / tot[2], 3), "s2": round(agg["Text-only"][3] / tot[3], 3)}

    # 부록 B.3 규칙과의 정합: 2만 미만은 선택 안 함, 선택하면 절반 이상 제거, 10만 초과는 대개 5만 이하
    small = [r for r in rows if r["s15"] < 20000]
    mid = [r for r in rows if r["s15"] >= 20000]
    big = [r for r in rows if r["s15"] > 100000]
    res["b3_rules"] = {
        "small_n": len(small), "small_kept_all": sum(1 for r in small if r["s2"] >= r["s15"]),
        "ge20k_n": len(mid), "ge20k_kept_over_half": sum(1 for r in mid if r["s2"] > r["s15"] / 2),
        "ge20k_kept_over_half_names": [r["name"] for r in mid if r["s2"] > r["s15"] / 2],
        "gt100k_n": len(big), "gt100k_stage2_over_50k": sum(1 for r in big if r["s2"] > 50000),
        "gt100k_over_50k_names": [(r["name"], r["s2"]) for r in big if r["s2"] > 50000],
    }
    s2_nonzero = [r for r in rows if r["s2"] > 0]
    res["stage2_source_size"] = {
        "n_sources": len(s2_nonzero),
        "mean_K": round(sum(r["s2"] for r in s2_nonzero) / len(s2_nonzero) / 1e3, 1),
        "median_K": sorted(r["s2"] for r in s2_nonzero)[len(s2_nonzero) // 2] / 1e3,
        "max": max(((r["s2"], r["name"]) for r in s2_nonzero)),
        "n_zero_in_stage2": sum(1 for r in rows if r["s2"] == 0),
    }

    # 평가 벤치마크의 학습 분할과 이름이 겹치는 원천(학습 분할인지 시험 분할인지는 표에서 알 수 없음)
    overlap_names = {"AI2D": "AI2D", "ChartQA": "ChartQA", "DocVQA": "DocVQA", "InfoVQA": "InfoVQA", "TextVQA": "TextVQA"}
    ov = {}
    for r in rows:
        if r["name"] in overlap_names:
            ov[r["name"]] = {"s15": r["s15"] * r["m15"], "s2": r["s2"] * r["m2"], "repeat_s15": r["m15"], "repeat_s2": r["m2"]}
    res["benchmark_named_sources"] = ov
    res["benchmark_named_share_s2"] = round(sum(v["s2"] for v in ov.values()) / tot[3], 4)
    res["benchmark_named_share_s15"] = round(sum(v["s15"] for v in ov.values()) / tot[2], 4)

    with open(OUT, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
