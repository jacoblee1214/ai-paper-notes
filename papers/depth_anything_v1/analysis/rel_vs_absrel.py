"""R2: 시차 공간 REL(MiDaS v3.1)과 깊이 공간 AbsRel(Depth Anything 표 2)의 비를 닫힌 식으로 계산한다.
시차 상대 오차 ε = (d̂ - d)/d 이면 깊이 z = 1/d 이고 깊이 AbsRel = |1/d̂ - 1/d|/(1/d) = |ε|/(1+ε).
numpy 없이 표준 라이브러리, 몬테카를로 없음(고정 격자와 이분법). 결과 rel_vs_absrel_results.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
A = lambda e: abs(e) / (1 + e)               # 깊이 AbsRel 기여
out = {}
# 1) 한 점 ε에서 깊이 AbsRel / 시차 REL 비
out["single_eps_ratio"] = {str(e): round(A(e) / abs(e), 3) for e in (-0.5, -0.2, -0.066, 0.066, 0.2, 0.5)}
# 2) 대칭 오차 분포 몇 가지(고정 격자 1,000,001점)에서 비
N = 1_000_001
def mean_ratio(dist):
    s_rel = s_abs = 0.0
    for i in range(N):
        u = i / (N - 1)
        e = dist(u)
        s_rel += abs(e); s_abs += A(e)
    return s_abs / s_rel
for lim in (0.066, 0.15):
    out[f"uniform[-a,a] a={lim} 비"] = round(mean_ratio(lambda u: lim * (2 * u - 1) * 1.0), 4)
import math
for scale in (0.066, 0.15):
    # 라플라스 분위수 격자(꼬리를 ε>-0.95로 자름)
    def lap(u, b=scale):
        u = min(max(u, 1e-9), 1 - 1e-9)
        e = b * math.log(2 * u) if u < 0.5 else -b * math.log(2 * (1 - u))
        return max(e, -0.95)
    out[f"laplace(b={scale}) 비"] = round(mean_ratio(lap), 4)
# 3) 비 R(2.1 ETH3D, 2.5 Sintel)이 되려면: 비율 f의 점이 ε = -s(예측 시차가 정답의 (1-s)배), 나머지는 같은 부호 작은 오차 e
def solve(rel, R, s):
    a = s / (1 - s)
    def N_of(f):
        e = (rel - f * s) / (1 - f)
        e = max(e, 0.0)
        return f * a + (1 - f) * e / (1 + e)
    lo, hi = 0.0, rel / s
    if N_of(hi) < R * rel - 1e-12:      # f 최대(모든 오차가 이 꼬리)에서도 비가 모자라면 불가능
        return "불가능(이 s의 최대 비 %.2f)" % (N_of(hi) / rel)
    for _ in range(200):
        mid = (lo + hi) / 2
        v = N_of(mid)
        if v is None or v < R * rel: lo = mid
        else: hi = mid
    f = (lo + hi) / 2
    return [round(f, 4), round((rel - f * s) / (1 - f), 4)]
cases = {"ETH3D v3.1 REL .066 → DA .139": (.066, .139), "ETH3D .061 → .139": (.061, .139),
         "Sintel .237 → .587": (.237, .587), "Sintel .209 → .587": (.209, .587)}
need = {}
for name, (rel, da) in cases.items():
    R = da / rel
    need[name] = {"비": round(R, 2), **{f"s={s}: (f, e)": solve(rel, R, s) for s in (0.5, 0.7, 0.9)}}
out["필요한 오차 꼬리(비율 f의 점이 시차를 s만큼 과소 예측, 나머지 평균 오차 e)"] = need
json.dump(out, open(os.path.join(HERE, "rel_vs_absrel_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
