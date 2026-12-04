"""논문의 표 수치(MATH 500문항, 표 1의 STEM 234문항)에 대한 표본 오차 검정과 internal 일관성 점검. 결과는 benchmark_stats_results.json.

문항별 결과 파일이 공개되어 있지 않아 같은 문항 짝 검정(McNemar)은 '불일치 문항 수 d'를 모른 채 한다.
  - PRM, ORM, 다수결의 정답 수 차 Δ = b - c (b: 앞 방법만 맞힘, c: 뒤 방법만 맞힘)는 표에서 정해진다.
  - 불일치 수 d = b + c는 모르므로 d를 훑어 McNemar 정확 검정(양측 이항)의 p를 구하고,
    '유의성이 사라지는 최대 d'(d_max)를 구한다. d가 d_max보다 작으면 유의하다.
  - 두 방법이 서로 독립이면 d가 최대에 가깝다(독립 가정은 보수적). 같은 문제에서 비슷한 풀이를 고르므로 실제 d는 이보다 작다.
  - 그림 6(난이도 5분위별 PRM·ORM, 벡터 판독)에서 '분위 안 독립' 가정의 d도 구한다. 같은 문제의 상관을 무시하므로 d의 상한에 가깝다.

실행: python3 -I analysis/benchmark_stats.py   (numpy, scipy; analysis/digitize_results.json이 있어야 함)
"""
import json
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats

HERE = Path(__file__).parent
D = json.loads((HERE / "digitize_results.json").read_text())
OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(c - h, 4), round(c + h, 4)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def pair_table(name, ka, kb, n, extra_d=()):
    delta = ka - kb
    rows = []
    # d는 delta와 같은 홀짝이어야 한다(b = (d + delta)/2가 정수)
    for d in sorted(set([delta, 60, 100, 150, 200, 250] + list(extra_d))):
        d = int(d)
        if d < delta or (d - delta) % 2:
            d += 1
        b = (d + delta) // 2
        c = d - b
        rows.append({"d": d, "b": b, "c": c, "z(Δ/√d)": round(delta / math.sqrt(d), 2), "McNemar 정확 p": round(mcnemar_exact(b, c), 5)})
    dmax = None  # 어떤 d에서도 유의하지 않으면 None
    for d in range(delta, 4 * n):
        if (d - delta) % 2:
            continue
        b = (d + delta) // 2
        if mcnemar_exact(b, d - b) < 0.05:
            dmax = d
    pa, pb = ka / n, kb / n
    se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    d_ind = round(n * (pa * (1 - pb) + pb * (1 - pa)))
    return {
        "정답 수": [ka, kb], "Δ(문항)": delta, "Δ(%p)": round(100 * delta / n, 2),
        "유의성이 유지되는 최대 d": dmax, "d_max / n": round(dmax / n, 3) if dmax is not None else None,
        "독립 가정 d": d_ind, "독립 가정 두 비율 z": round((pa - pb) / se, 2),
        "독립 가정 두 비율 p(양측)": round(2 * (1 - stats.norm.cdf(abs((pa - pb) / se))), 4),
        "d 훑기": rows,
    }


# ---- 1. MATH 500문항, 그림 3의 마지막 점(N=1860)과 표 4
n = 500
vals = {"PRM": 78.2, "ORM": 72.4, "다수결": 69.6}
k = {m: round(v * n / 100) for m, v in vals.items()}
OUT["500문항 정답 수와 Wilson 95% 구간"] = {m: {"정답 수": k[m], "비율": k[m] / n, "Wilson": wilson(k[m], n)} for m in vals}
# 그림 6 판독으로 분위 안 독립 가정의 d 추정 (N=1000 점, 분위당 100문항 가정)
f6 = D["fig6"]
d_q = 0.0
a_all, b_all = [], []
for q, v in f6.items():
    a, b = v["PRM"][-1], v["ORM"][-1]
    a_all.append(a)
    b_all.append(b)
    d_q += 100 * (a * (1 - b) + b * (1 - a))
OUT["그림 6 판독(N=1000)에서 분위 평균"] = {"PRM": round(float(np.mean(a_all)), 4), "ORM": round(float(np.mean(b_all)), 4),
                                    "분위 안 독립 가정 불일치 문항 수 d(PRM 대 ORM)": round(d_q, 1)}
OUT["PRM 대 ORM"] = pair_table("PRM-ORM", k["PRM"], k["ORM"], n, extra_d=[round(d_q)])
OUT["PRM 대 다수결"] = pair_table("PRM-MV", k["PRM"], k["다수결"], n)
OUT["ORM 대 다수결"] = pair_table("ORM-MV", k["ORM"], k["다수결"], n)

# ---- 표 4: neutral 처리와 집계 방식 (모두 best-of-1860, 500문항)
t4 = {"곱, neutral=긍정": 78.2, "최솟값, neutral=긍정": 77.6, "곱, neutral=부정": 77.4, "최솟값, neutral=부정": 77.8}
base = round(78.2 * n / 100)
OUT["표 4 정답 수 차"] = {}
for name, v in t4.items():
    kk = round(v * n / 100)
    OUT["표 4 정답 수 차"][name] = {"정답 수": kk, "최고 대비 차(문항)": base - kk,
                                "최고와 같은지 보는 McNemar 최소 d에서의 p": round(mcnemar_exact(base - kk, 0), 4) if base > kk else None,
                                "유의성이 유지되는 최대 d": pair_table(name, base, kk, n)["유의성이 유지되는 최대 d"] if base > kk else None}

# ---- 2. 표 1: 최근 STEM 시험
tbl = {
    "AP Calculus": (45, 68.9, 86.7, 80.0),
    "AP Chemistry": (60, 68.9, 80.0, 71.7),
    "AP Physics": (45, 77.8, 86.7, 82.2),
    "AMC10/12": (84, 49.1, 53.2, 32.8),
}
agg_paper = (63.8, 72.9, 61.3)
ns = [v[0] for v in tbl.values()]
w = np.array(ns) / sum(ns)
rec = []
for j, m in enumerate(("ORM", "PRM", "다수결")):
    x = np.array([v[1 + j] for v in tbl.values()])
    rec.append(round(float((w * x).sum()), 2))
OUT["표 1 재계산"] = {
    "문항 수 합": sum(ns), "본문 5절의 문항 수": 224,
    "문항 가중 평균(ORM, PRM, 다수결)": rec, "표의 합계 행": list(agg_paper),
    "차이": [round(r - a, 2) for r, a in zip(rec, agg_paper)],
    "반올림 허용 오차(행 4개 각 ±0.05의 가중합)": 0.05,
}
grid = {}
for sub, (nn, o, p_, m) in tbl.items():
    grid[sub] = {meth: {"값": v, "k=v*n/100": round(v * nn / 100, 2), "격자(k/n)에 맞음": abs(round(v * nn / 100) / nn * 100 - v) < 0.051}
                 for meth, v in (("ORM", o), ("PRM", p_), ("다수결", m))}
OUT["표 1 정수 격자 점검"] = grid
OUT["표 1 PRM 대 ORM"] = {}
for sub, (nn, o, p_, m) in tbl.items():
    dl = (p_ - o) * nn / 100
    OUT["표 1 PRM 대 ORM"][sub] = {"차(%p)": round(p_ - o, 1), "차(문항)": round(dl, 1),
                                 "유의성이 유지되는 최대 d (Δ=정수 반올림)": pair_table(sub, round(p_ * nn / 100), round(o * nn / 100), nn)["유의성이 유지되는 최대 d"] if round(p_ * nn / 100) > round(o * nn / 100) else None}
tot = sum(ns)
kp, ko, km = (round(rec[1] * tot / 100), round(rec[0] * tot / 100), round(rec[2] * tot / 100))
OUT["표 1 합계 PRM 대 ORM"] = pair_table("agg", kp, ko, tot)
OUT["표 1 합계 PRM 대 다수결"] = pair_table("agg", kp, km, tot)

# ---- 3. 능동 학습 2.6배의 민감도(그림 4a 판독 점에서)
al = D["fig4a"]["PRM + 능동 학습"]
un = D["fig4a"]["PRM (PRM_large 과정 감독)"]
xa, ya = np.log10(al["x_per_problem"]), np.array(al["pct"])
xu, yu = np.log10(un["x_per_problem"]), np.array(un["pct"])
sa, aa = np.polyfit(xa, ya, 1)
su, au = np.polyfit(xu, yu, 1)
sens = {}
for y in (52, 54, 56, 58, 59):
    sens[str(y)] = round(float(10 ** ((y - au) / su - (y - aa) / sa)), 3)
OUT["능동 학습 배율의 정답률별 값(전체 점 직선 적합)"] = sens
# 점마다 직접: 능동 학습 곡선의 각 점과 같은 정답률을 균일 곡선이 내는 데이터 양(구간 선형 보간)
direct = []
for x, y in zip(al["x_per_problem"], al["pct"]):
    if yu.min() <= y <= yu.max():
        x_un = 10 ** float(np.interp(y, yu, xu))
        direct.append({"능동 학습 x": x, "정답률": y, "균일 곡선이 같은 정답률에 필요한 x": round(x_un, 2), "배율": round(x_un / x, 2)})
OUT["능동 학습 점별 직접 배율(보간)"] = direct
# 점 하나당 정답률 오차가 있을 때(그림 4a의 SD는 시드 3개): 작은 N 쪽 점은 x가 1-2라 배율이 y 오차에 민감하다
OUT["그림 4a 균일 곡선의 기울기(%p/decade)"] = round(float(su), 3)
OUT["그림 4a 정답률 1%p는 데이터 배율로"] = round(float(10 ** (1 / su)), 3)

# ---- 4. 표 3의 합 행 일치
w_steps = (74.1 - 73.1) / (74.1 - 58.6)
w_sol = (14.2 - 13.2) / (85.1 - 13.2)
OUT["표 3 합 행이 가리키는 1단계 비중"] = {"단계 라벨 기준": round(w_steps, 4), "풀이 기준": round(w_sol, 4),
                                  "논문 본문: 1단계는 약 5%(40K/800K)": 0.05,
                                  "공개 파일 풀이 비율 1055/101599": round(1055 / 101599, 4)}

(HERE / "benchmark_stats_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
print(json.dumps(OUT, ensure_ascii=False, indent=1))
