"""부록 D의 모델 식별 정밀도(그림 10)를 상수 바닥·기준률과 비교한다. 닫힌 식 산술(Wilson, 베이즈)만 한다.

입력은 그림 10에서 눈으로 읽은 값(읽기 오차 약 +-0.02)이다. N=200, 25%(=50개)가 표적 모델의 응답, K = N * (추측 비율).
Precision@K = TP/K. 표적 50개, 비표적 150개.
실행: python3 -I analysis/identification.py -> analysis/identification_results.json
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "identification_results.json"
N, POS = 200, 50
NEG = N - POS
FRACS = [0.05, 0.10, 0.15, 0.20, 0.25]
# 그림 10에서 읽은 값 (부록 D, 20쪽)
READ = {
    "llama-3-70b-instruct": [1.00, 1.00, 1.00, 0.95, 0.92],
    "gemma-2-2b-it": [0.90, 0.90, 0.90, 0.90, 0.82],
    "llama-3-8b-instruct": [0.90, 0.90, 0.90, 0.90, 0.84],
    "llama-3.1-70b-instruct": [0.80, 0.85, 0.83, 0.83, 0.76],
    "llama-3.1-8b-instruct": [0.80, 0.90, 0.83, 0.78, 0.70],
    "gemma-1.1-7b-it": [0.90, 0.95, 0.83, 0.78, 0.62],
    "qwen2-72b-instruct": [0.60, 0.70, 0.77, 0.78, 0.74],
    "gpt-4o-mini": [0.50, 0.40, 0.37, 0.35, 0.32],
    "gpt-3.5-turbo": [0.40, 0.45, 0.43, 0.42, 0.44],
    "gpt-4o": [0.40, 0.45, 0.43, 0.40, 0.38],
}
PROPRIETARY = {"gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o"}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def ppv(lr, prior):
    o = lr * prior / (1 - prior)
    return o / (1 + o)


def main():
    rows = {}
    prior_real = 2 / 55  # 무작위 쌍에서 한 모델이 낄 확률(균일 표집 가정)
    for m, vals in READ.items():
        r = []
        for f, p in zip(FRACS, vals):
            K = round(N * f)
            tp = round(K * p)
            lo, hi = wilson(tp, K)
            fp = K - tp
            tpr, fpr = tp / POS, fp / NEG
            lr = tpr / fpr if fpr > 0 else float("inf")
            r.append({
                "K": K, "prec": tp / K, "TP": tp, "wilson95": [round(lo, 3), round(hi, 3)],
                "above_0.25_floor": lo > 0.25, "TPR": round(tpr, 3), "FPR": round(fpr, 4),
                "LR+": None if lr == float("inf") else round(lr, 2),
                "PPV@3.6%": None if lr == float("inf") else round(ppv(lr, prior_real), 3),
                "Youden_J": round(tpr - fpr, 3),
            })
        rows[m] = r
    # 요약: K=30(15%)와 K=50(25%)
    summ = {}
    for m in READ:
        s30, s50 = rows[m][2], rows[m][4]
        summ[m] = {"K30": [s30["prec"], s30["wilson95"], s30["PPV@3.6%"]], "K50": [s50["prec"], s50["wilson95"], s50["PPV@3.6%"]]}
    # 표적 실행 예: 스트림 10K 전투, 표적이 낀 비율 2/55, 응답 두 개를 각각 검사, K=30 지점의 TPR/FPR
    ex = {}
    for m in ("llama-3.1-70b-instruct", "gpt-4o"):
        s = rows[m][2]
        n_with = 10_000 * prior_real
        n_without = 10_000 - n_with
        hits = n_with * s["TPR"]  # 표적 쪽 응답을 맞게 표시 (한 쪽만 검사 가정)
        false = n_without * 2 * s["FPR"]  # 표적이 없는 전투의 두 응답 중 거짓 표시
        ex[m] = {"표적이 낀 전투": round(n_with), "맞게 표시": round(hits), "거짓 표시": round(false),
                 "표시 중 정답 비율": round(hits / (hits + false), 3), "직접표 회수율 TPR": s["TPR"]}
    out = {"읽은 값": READ, "행": rows, "요약": summ, "실행 예(10K 스트림)": ex, "base_rate_in_test": 0.25, "base_rate_real_assumed": prior_real}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in READ:
        print(m, summ[m])
    print(json.dumps(ex, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
