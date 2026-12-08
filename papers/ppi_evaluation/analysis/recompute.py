"""논문의 부록 표 8-19(지표별 PPSR와 다른 메타 지표)에서 다시 계산할 수 있는 것을 계산한다.

입력: table_ppsr.json (표 8, 10, 12, 14, 16, 18), table_segment.json (표 9, 11, ..., 19).
  둘 다 논문 PDF에서 pdftotext로 옮긴 값(소수 셋째 자리까지 반올림)이다.
출력: recompute_results.json
  1) 데이터셋별 PPSR 분포와 PPSR가 뜻하는 최대 절감 (표 8-19)
  2) 논문 설정 U=800에서 L별 분산 절감, 구간 폭 감소, 사람 라벨 필요량 (§5, Prop. 5)
  3) 표 3의 '서로 다른 값 수' 재계산 (r, rho, tau, SPA, PPSR)
  4) PPSR 순위와 다른 메타 지표 순위의 Spearman 상관 (§6.7 "시스템 수준과 다르고 PDP와 가깝다")
실행 1초 미만. 원자료(WMT 점수)는 쓰지 않는다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import minimal_impl as m

HERE = Path(__file__).resolve().parent
sysT = json.loads((HERE / "table_ppsr.json").read_text(encoding="utf-8"))
segT = json.loads((HERE / "table_segment.json").read_text(encoding="utf-8"))
PAPER_TABLE3_DISTINCT = {  # 논문 표 3 왼쪽 (서로 다른 값 수): r, rho, tau, SPA, PPSR
    "WMT22 en-de": (31, 23, 14, 31, 31),
    "WMT22 en-ru": (30, 23, 16, 30, 30),
    "WMT22 zh-en": (31, 27, 18, 31, 31),
    "WMT23 en-zh": (34, 26, 20, 34, 34),
    "WMT23 ja-en": (35, 22, 13, 35, 35),
    "WMT24 cs-uk": (25, 17, 14, 25, 25),
}

out = {"per_dataset": {}, "table3_distinct": {}, "spearman_with_ppsr": {}, "paper_setting": {}}

for ds, t in sysT.items():
    rows = t["rows"]
    p = np.array([r["ppsr"] for r in rows])
    best = rows[0]
    out["per_dataset"][ds] = {
        "n_metrics": len(rows),
        "best_metric": best["metric"],
        "best_ppsr": float(p.max()),
        "median_ppsr": float(np.median(p)),
        "min_ppsr": float(p.min()),
        "n_ppsr_ge_0.10": int((p >= 0.10).sum()),
        "best_rho_rms": round(math.sqrt(p.max()), 3),  # sqrt(PPSR) = 쌍별 상관의 제곱평균제곱근
        "best_labels_needed_per_100_human_U_inf": round(m.labels_needed(100, math.sqrt(p.max()), np.inf), 1),
        "best_labels_needed_per_100_human_U800_n400": round(m.labels_needed(400, math.sqrt(p.max()), 800) / 4, 1),
    }
    out["paper_setting"][ds] = {
        f"L={L}": {
            "var_reduction": round(m.saving_ratio(math.sqrt(p.max()), L, 800), 4),
            "ci_width_reduction": round(1 - math.sqrt(1 - m.saving_ratio(math.sqrt(p.max()), L, 800)), 4),
        }
        for L in (20, 100, 200)
    }

    # 표 3: 서로 다른 값 수 (반올림 3자리 기준)
    seg = segT[ds]["rows"]
    cols = {k: [r[k] for r in rows] for k in ("r", "rho", "tau", "spa", "ppsr")}
    ours = tuple(len(set(cols[k])) for k in ("r", "rho", "tau", "spa", "ppsr"))
    out["table3_distinct"][ds] = {"ours_rounded": ours, "paper": PAPER_TABLE3_DISTINCT[ds], "n_metrics": len(rows)}

    # Spearman(PPSR 순위, 다른 메타 지표 순위)
    sp = {}
    for k in ("r", "rho", "tau", "spa"):
        sp[f"system_{k}"] = round(float(stats.spearmanr(cols["ppsr"], cols[k]).statistic), 3)
    seg_ppsr = np.array([r["ppsr"] for r in seg])
    assert np.allclose(seg_ppsr, p), "표 8과 표 9의 PPSR 열이 같아야 한다"
    for k in ("input_r", "global_r", "system_r", "pdp"):
        sp[f"segment_{k}"] = round(float(stats.spearmanr(seg_ppsr, [r[k] for r in seg]).statistic), 3)
    out["spearman_with_ppsr"][ds] = sp

# 데이터셋 평균
keys = next(iter(out["spearman_with_ppsr"].values())).keys()
out["spearman_with_ppsr_mean"] = {k: round(float(np.mean([v[k] for v in out["spearman_with_ppsr"].values()])), 3) for k in keys}

# 5) 분포 이동(언어쌍·연도)에 따른 PPSR 순위 변화: 데이터셋 사이 공통 지표의 PPSR Spearman
names = list(sysT)
cross = {}
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        ra = {r["metric"]: r["ppsr"] for r in sysT[names[a]]["rows"]}
        rb = {r["metric"]: r["ppsr"] for r in sysT[names[b]]["rows"]}
        common = sorted(set(ra) & set(rb))
        if len(common) >= 10:
            top_a = set(sorted(common, key=lambda k: -ra[k])[:5])
            top_b = set(sorted(common, key=lambda k: -rb[k])[:5])
            cross[f"{names[a]} vs {names[b]}"] = {
                "n_common_metrics": len(common),
                "spearman": round(float(stats.spearmanr([ra[k] for k in common], [rb[k] for k in common]).statistic), 3),
                "top5_overlap": len(top_a & top_b),
            }
out["cross_dataset_ppsr_rank_agreement"] = cross
out["best_metric_by_dataset"] = {ds: v["best_metric"] for ds, v in out["per_dataset"].items()}

# 6) 표본 r^2의 상향 편향: rho=0이면 r^2 ~ Beta(1/2, (n-2)/2)이라 E[r^2] = 1/(n-1)  (닫힌 형태)
out["sample_r2_bias_at_rho0"] = {str(n): round(float(stats.beta(0.5, (n - 2) / 2).mean()), 4) for n in (20, 50, 100, 200, 1000)}

# 논문 예시 (§5.2)
out["example_ppsr_0.4"] = {"labels_needed_per_1000": m.labels_needed(1000, math.sqrt(0.4), np.inf)}

(HERE / "recompute_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"per_dataset": out["per_dataset"], "table3": out["table3_distinct"], "spearman_mean": out["spearman_with_ppsr_mean"]}, indent=1, ensure_ascii=False))
