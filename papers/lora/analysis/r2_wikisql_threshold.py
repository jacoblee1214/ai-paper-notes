"""R2: WikiSQL 검증 표본 수와 표 4의 격차가 표본 오차 안인지 구간을 갱신한다.

검증 표본 수 8,421은 논문 부록 D.3("WikiSQL ... 56,355/8,421 training/validation examples")에 적혀 있다. 웹 조회 없이 논문 텍스트(paper/paper.txt)에서 찾아 확인하고,
03 §4가 "논문 밖 값"이라 적었던 것을 고친다. 표 4의 캡션은 "logical form validation accuracy"라 적는다.
닫힌 식: Wilson 구간, 독립 두 비율의 격차 임계, 같은 검증 집합이므로 짝 검정이 유의하려면 판정이 엇갈린 문항이 몇 개 이하여야 하는가.
결과: r2_wikisql_threshold_results.json. 실행: python r2_wikisql_threshold.py (paper/paper.txt가 analysis/의 상위 폴더에 있으면 표본 수를 논문에서 읽어 확인)
"""
import json
import math
import re
from pathlib import Path

import minimal_impl as m

HERE = Path(__file__).parent


def main():
    n = 8421
    paper = HERE.parent / "paper" / "paper.txt"
    found = None
    if paper.exists():
        txt = paper.read_text(encoding="utf-8")
        mt = re.search(r"WikiSQL is introduced in Zhong et al\. \(2017\) and contains 56, ?355/8, ?421 training/validation", re.sub(r"\s+", " ", txt))
        found = bool(mt)
    res = {"n_validation": n, "paper_appendix_D3_states_56355_8421": found}
    for name, p in (("FT", 0.738), ("LoRA_4.7M", 0.734), ("LoRA_37.7M", 0.740)):
        lo, hi = m.wilson(round(p * n), n)
        res[f"wilson95_{name}"] = {"p": p, "lo": lo, "hi": hi, "half_width": (hi - lo) / 2}
    se_diff = math.sqrt(2 * 0.738 * 0.262 / n)
    res["independent_diff_threshold_pt"] = 1.96 * se_diff * 100
    res["seed_fluctuation_reported_pt"] = 0.5
    # 같은 검증 집합: 격차 g(%p)가 k문항이면 짝 검정 z = k / sqrt(d) (d = 엇갈린 문항 수)가 1.96을 넘으려면 d <= (k / 1.96)^2
    pair = {}
    for name, g in (("LoRA_4.7M_minus_FT", -0.4), ("LoRA_37.7M_minus_FT", 0.2), ("gap_1.0", 1.0)):
        k = abs(g) / 100 * n
        d = (k / 1.96) ** 2
        pair[name] = {"gap_pt": g, "items": k, "max_discordant_items_for_paired_z_gt_1.96": d, "max_discordant_fraction": d / n, "min_discordant_items": k}
    res["paired_threshold"] = pair
    (HERE / "r2_wikisql_threshold_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
