"""표 2(조화 BT 방어), 부록 E(회귀), 부록 F(규모) 인쇄값의 산술 재계산. 표집 없음.

실행: python3 -I analysis/defense_regression.py -> analysis/defense_regression_results.json
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "defense_regression_results.json"
M = 55
PAIRS = M * (M - 1) // 2

# 표 2: beta, 평균 최대 이득, 최대 이득, 일반 BT와의 Kendall tau
T2 = [(0.0, 2.74, 15, 1.0), (0.25, 2.74, 14, 0.993), (0.50, 2.63, 10, 0.974), (0.75, 2.81, 8, 0.946), (1.00, 4.39, 12, 0.852)]
# 부록 E: (R2, RMSE, 특성 수 p=11, n=55 모델)
REG = {"전략적 투표": (0.660, 2.75), "전략적 프롬프트": (0.518, 2.67), "전략적 지명": (0.557, 1.85)}


def main():
    d = {}
    rows = []
    for b, mean, mx, tau in T2:
        disc = (1 - tau) / 2 * PAIRS
        rows.append({"beta": b, "mean_best_boost": mean, "max_boost": mx, "tau": tau,
                     "불일치 쌍 비율 (1-tau)/2": round((1 - tau) / 2, 4), "불일치 쌍 수(1485쌍 중)": round(disc, 1)})
    d["table2"] = rows
    d["table2_notes"] = {
        "평균 이득 0.75 대 0": 2.81 - 2.74,
        "최대 이득 단조인가(0,.25,.5,.75,1)": [r["max_boost"] for r in rows],
        "평균 이득 beta=1 대 0 (배)": round(4.39 / 2.74, 2),
    }
    reg = {}
    for k, (r2, rmse) in REG.items():
        n, p = 55, 11
        adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        sd_y = rmse / math.sqrt(1 - r2)  # 훈련 RMSE와 R2가 같은 자료에서라는 가정
        reg[k] = {"train_R2": r2, "RMSE": rmse, "조정 R2(OLS 근사, n=55,p=11)": round(adj, 3), "암시된 y 표준편차": round(sd_y, 2), "n/p": round(n / p, 1)}
    d["regression"] = reg
    # 부록 F: 배율 25-200%에서 10% 조작 시 이득 기울기 p>>0.05 의 의미: 표 개수(점) 수
    d["scaling_note"] = "배율 25~200%의 점 수와 시드 수는 본문에 없음. 100K 초과는 기존 100K 전투의 재표집(복제)이라 새 정보가 없음"
    # 지명 공격의 비용 산술: 10개 사본, 사본 하나 = C의 모든 전투 복제
    mean_b = 2 * 100_000 / M
    d["nomination_cost"] = {"모델당 평균 전투 수(100K, 55모델)": round(mean_b), "10사본 평균": round(10 * mean_b), "10사본 / 전체": round(10 * mean_b / 100_000, 3),
                           "최다 전투 모델(14,000)의 10사본": 140_000, "그 비율": 1.4, "2위(10,000)": 100_000}
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(d, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
