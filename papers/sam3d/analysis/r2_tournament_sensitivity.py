"""R2: 순차 토너먼트 환산(03 §2.2)의 경쟁 모델 세기 불균등 민감도. 정확한 열거(모든 순서 m!개, 난수 없음).

모형: 모델 m개(SAM 3D + 경쟁 m-1개)가 무작위 순서로 늘어서 (1번 대 2번) -> 승자 대 3번 -> ... 식으로 순차 선택(논문 D.2의 서술).
쌍 승률은 Bradley-Terry: P(a가 b를 이김) = s_a / (s_a + s_b). 경쟁 모델 세기는 최강/최약 비 r의 등비수열.
그림 8에서 읽은 SAM 3D 비율(sam3d_checks_results.json의 fig8)을 내는 s_0을 풀고, 각 경쟁 모델에 대한 일대일 승률·승패비를 구한다.
r = 1이면 기존 동질 환산(03 §2.2)과 같아야 한다.
실행: python3 analysis/r2_tournament_sensitivity.py
"""
import json, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent
fig8 = json.load(open(HERE / "sam3d_checks_results.json"))["fig8"]

def share(s0, comps):
    s = [s0] + list(comps); m = len(s)
    tot = 0.0; n = 0
    for perm in itertools.permutations(range(m)):
        n += 1
        # 챔피언 분포: dict idx -> prob
        champ = {perm[0]: 1.0}
        for nxt in perm[1:]:
            new = {}
            for c, pc in champ.items():
                pw = s[nxt] / (s[nxt] + s[c])  # 새 참가자가 이길 확률
                new[nxt] = new.get(nxt, 0.0) + pc * pw
                new[c] = new.get(c, 0.0) + pc * (1 - pw)
            champ = new
        tot += champ.get(0, 0.0)
    return tot / n

def comps_for(m, r):
    k = m - 1
    if k == 1: return [1.0]
    raw = [r ** (j / (k - 1)) for j in range(k)]          # 최약 1, 최강 r
    g = 1.0
    for x in raw: g *= x
    g **= 1 / k
    return [x / g for x in raw]                           # 기하평균 1로 정규화

def solve_s0(target, comps):
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        if share(mid, comps) < target: lo = mid
        else: hi = mid
    return (lo * hi) ** 0.5

R = {"model": "Bradley-Terry + 순차 토너먼트, 정확한 열거", "rows": {}}
rs = [1.0, 1.5, 2.0, 2.4, 3.0, 5.0]
for name, v in fig8.items():
    m = v["n_models"]; S = v["share_pct"] / 100
    out = {"share_pct": v["share_pct"], "n_models": m, "homogeneous_conversion_odds": v["model_implied_odds"], "by_r": {}}
    for r in rs:
        c = comps_for(m, r)
        s0 = solve_s0(S, c)
        p = [s0 / (s0 + x) for x in c]
        odds = [x / (1 - x) for x in p]
        out["by_r"][str(r)] = {"odds_vs_weakest_competitor": max(odds), "odds_vs_strongest_competitor": min(odds),
                               "p_vs_strongest": min(p), "odds_geomean": (lambda o: __import__("math").exp(sum(map(__import__("math").log, o)) / len(o)))(odds)}
    R["rows"][name] = out
# 5:1 이 가장 강한 경쟁 모델에 대해서도 성립하는 최대 r (실제 영상 물체·장면 6개 집합)
thr = {}
for name, out in R["rows"].items():
    ok = [float(r) for r, d in out["by_r"].items() if d["odds_vs_strongest_competitor"] >= 5.0]
    thr[name] = {"max_r_in_grid_where_strongest_odds_ge_5": max(ok) if ok else None}
R["five_to_one_vs_strongest"] = thr
R["r_hint_from_table8"] = {"ISO3D Trellis vs HY3D-2.1 odds ratio": round(4.29 / 1.76, 2), "SA-3DAO Trellis vs HY3D-2.0 odds ratio": round(6.69 / 3.44, 2)}
json.dump(R, open(HERE / "r2_tournament_sensitivity_results.json", "w"), ensure_ascii=False, indent=1)
for name, out in R["rows"].items():
    print(name, out["share_pct"], "homog", out["homogeneous_conversion_odds"])
    for r, d in out["by_r"].items():
        print("   r", r, {k: round(x, 2) for k, x in d.items()})
print(thr, R["r_hint_from_table8"])
