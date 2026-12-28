"""R6: 표 15의 제로샷 행동 인식 평균(1B 55.5, 6B 56.9, 이득 +1.4)의 정의를 복원한다. 표 5와 표 6의 가능한 열(11개) 부분집합 2,047개를
전수 열거해 1B·6B 평균이 인쇄값과 반올림 범위(±0.05)에서 동시에 맞는 집합을 찾는다. 몬테카를로 없음. 결과: table15_subsets_results.json
값은 논문 표 5, 6의 인쇄값(InternVideo2-clip-1B / 6B 행)이다.
"""
import itertools, json
from pathlib import Path

COLS = {  # (1B, 6B)
    "UCF": (88.8, 89.5), "HMDB": (53.9, 56.7), "MiT": (31.6, 32.9), "SSv2-MC": (61.5, 63.5), "Charades": (32.9, 34.6),
    "K400_top1": (73.1, 72.7), "K400_AVG": (82.4, 82.2), "K600_top1": (72.8, 71.7), "K600_AVG": (81.8, 81.2),
    "K700_top1": (64.9, 64.2), "K700_AVG": (75.2, 75.2),
}
T1, T6, TG = 55.5, 56.9, 1.4
names = list(COLS)
res = {"printed": {"1B": T1, "6B": T6, "gain": TG}, "columns": COLS, "caption_stated_subset": ["K400", "SSv2", "MiT"], "matches_both": [], "matches_1B_only": [], "matches_6B_only": []}
n_sub = 0
for r in range(1, len(names) + 1):
    for sub in itertools.combinations(names, r):
        n_sub += 1
        m1 = sum(COLS[c][0] for c in sub) / r; m6 = sum(COLS[c][1] for c in sub) / r
        ok1, ok6 = abs(m1 - T1) <= 0.05 + 1e-9, abs(m6 - T6) <= 0.05 + 1e-9
        rec = {"columns": list(sub), "mean_1B": round(m1, 3), "mean_6B": round(m6, 3), "gain": round(m6 - m1, 3)}
        if ok1 and ok6:
            res["matches_both"].append(rec)
        elif ok1:
            res["matches_1B_only"].append(rec)
        elif ok6:
            res["matches_6B_only"].append(rec)
res["n_subsets_enumerated"] = n_sub
# 캡션이 말한 K400, SSv2, MiT에 해당하는 조합(K400은 top-1 또는 AVG)
cap = {}
for k in ("K400_top1", "K400_AVG"):
    sub = [k, "SSv2-MC", "MiT"]
    cap[k] = {"mean_1B": round(sum(COLS[c][0] for c in sub) / 3, 3), "mean_6B": round(sum(COLS[c][1] for c in sub) / 3, 3)}
    cap[k]["gain"] = round(cap[k]["mean_6B"] - cap[k]["mean_1B"], 3)
res["caption_subset_means"] = cap
res["n_matches_both"] = len(res["matches_both"])
Path(__file__).with_name("table15_subsets_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k not in ("columns",)}, indent=1, ensure_ascii=False)[:3500])
