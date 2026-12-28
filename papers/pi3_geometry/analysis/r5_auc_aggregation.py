"""R5: 풀링 AUC와 범주 평균 AUC의 차이의 닫힌 식 상한 (표집 없음).

AUC@T = mean(cumsum(normalized_histogram)) 는 오차 분포(CDF)에 대해 선형이다(공식 `relpose/metric.py::calculate_auc_np`).
따라서 범주 c가 쌍 비중 w_c(합 1)이고 범주별 AUC가 A_c이면
    풀링 AUC = sum_c w_c A_c,   범주 평균 AUC = (1/K) sum_c A_c,
    차이 = sum_c (w_c - 1/K) A_c.
A_c가 [A_min, A_max]에 있으면 |차이| <= TV(w, 균등) * (A_max - A_min), TV = sum_{w_c > 1/K} (w_c - 1/K). (등호 도달 가능)
시퀀스마다 쌍 수가 같으면(10프레임 -> 45쌍) 풀링 AUC = 시퀀스 평균 AUC(정확).
실행: python3 analysis/r5_auc_aggregation.py   (결과 JSON만 쓴다. 공식 seq-id-map은 .scratch/eval/ 에 있으면 읽는다)
"""
import json, itertools, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SCR = HERE.parent / ".scratch" / "eval"
R = {}

def auc_from_errors(e, T=30):
    h, _ = np.histogram(e, bins=np.arange(T + 1)); return float(np.mean(np.cumsum(h / len(e))))

# 1. 선형성 검산(결정적 오차 격자 사용, 난수 없음): 범주 3개, 크기 불균등
def grid_err(n, scale):   # n개 오차: 분위수 격자에서 지수 분포 분위수(결정적)
    q = (np.arange(n) + 0.5) / n
    return -scale * np.log1p(-q)
cats = {"a": grid_err(600, 4.0), "b": grid_err(300, 10.0), "c": grid_err(100, 25.0)}
pooled = auc_from_errors(np.concatenate(list(cats.values())))
per = {k: auc_from_errors(v) for k, v in cats.items()}
n = np.array([len(v) for v in cats.values()], float); w = n / n.sum()
R["linearity_check"] = {"pooled": pooled, "sum_w_A": float(sum(w * np.array(list(per.values())))), "category_mean": float(np.mean(list(per.values()))),
                        "abs_err_linearity": abs(pooled - float(sum(w * np.array(list(per.values())))))}

# 2. 평가 구성: 공식 seq-id-map에서 시퀀스당 프레임 수와 쌍 수
seq = {}
for name in ("CO3Dv2", "Re10K"):
    f = SCR / f"{name}_relpose_seq-id-map_seed42.json"
    if f.exists():
        d = json.load(open(f)); counts = sorted({len(v) for v in d.values()})
        seq[name] = {"n_sequences": len(d), "frames_per_sequence": counts, "pairs_per_sequence": [c * (c - 1) // 2 for c in counts]}
R["official_seq_id_map"] = seq
R["equal_pairs_so_pooled_equals_sequence_mean"] = all(len(v["pairs_per_sequence"]) == 1 for v in seq.values()) if seq else None

# 3. 범주 가중 불균형별 TV와 상한(포인트). CO3Dv2: 시퀀스 2,506개, 범주 41개(VGGT 평가 범주 수). 범주별 시퀀스 수는 공개 파일에 없어 형태를 가정한다.
K, N = 41, 2506
def tv(counts):
    w = np.array(counts, float); w /= w.sum(); return float(np.maximum(w - 1 / K, 0).sum())
patterns = {}
mean_c = N / K
for ratio in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
    # 절반(20개)은 큰 범주, 나머지는 작은 범주, 큰/작은 = ratio, 합 = N
    nb, ns = 20, 21
    small = N / (nb * ratio + ns); big = ratio * small
    patterns[f"ratio_{ratio}"] = {"TV": tv([big] * nb + [small] * ns), "big": big, "small": small}
R["tv_by_imbalance_ratio"] = patterns
# 기대 시퀀스 수 편차: 균등 61.1에서 +-30% 정도 흩어진 선형 분포
lin = list(np.linspace(0.7, 1.3, K) * mean_c)
R["tv_linear_spread_30pct"] = tv(lin)
R["upper_bound_points"] = {f"TV{t}_spread{d}": round(100 * t * d / 100, 2) for t in (0.02, 0.05, 0.1, 0.2) for d in (10, 20, 30, 40)}
# 필요한 TV: 두 점수 차이 0.39점(CO3Dv2 88.59 대 88.2)을 설명하려면 TV >= 0.39/Delta
need = {}
for d in (10, 20, 30, 40):
    need[f"Delta_{d}pts"] = {"TV_needed_for_0.39": 0.39 / d, "TV_needed_for_7.7(Re10K gap)": 7.7 / d}
R["tv_needed"] = need
R["note_re10k"] = "Re10K는 범주 없음 + 시퀀스당 45쌍이라 풀링 = 시퀀스 평균: 집계 방식(풀링 대 범주 평균)으로는 77.62 대 85.3(7.7점)을 설명할 수 없다."
json.dump(R, open(HERE / "r5_auc_aggregation_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("linearity_check", "official_seq_id_map", "tv_by_imbalance_ratio", "tv_linear_spread_30pct", "tv_needed")}, ensure_ascii=False, indent=1))
