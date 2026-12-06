"""짝 데이터가 없어서 쌍 불일치율 d를 범위로 두고 McNemar 정규 근사의 p를 계산한다(n=220 합산 근사).
d_min=|차이|(한쪽이 다른 쪽을 포함), d_max=min(p1+p2, 2-p1-p2)(겹침 최소), d_mid는 둘의 평균.
d_max에서도 유의하면 어떤 짝 구조에서도 유의, d_min에서만 유의하면 짝 데이터가 있어야 판단 가능."""
import json, math, os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import *
n = 220
def norm_p(z): return math.erfc(abs(z)/math.sqrt(2))
def pair(p1, p2, n=n):
    diff = p1-p2; ad = abs(diff)
    dmax = min(p1+p2, 2-p1-p2); dmin = ad
    res = {}
    for name, d in (("d_min", dmin), ("d_mid", (dmin+dmax)/2), ("d_max", dmax)):
        var = max(d-diff*diff, 1e-9)/n
        res[name] = norm_p(diff/math.sqrt(var))
    return res
def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); rej = [False]*len(ps)
    for r, i in enumerate(order):
        if ps[i] <= alpha/(len(ps)-r): rej[i] = True
        else: break
    return rej
out = {}
names = {0: "AAO", 1: "Hdr_Binary", 2: "Hdr_StepByStep", 3: "StaticAgentic", 4: "DynamicAgentic"}
for kind, j in (("agent", 0), ("step", 1)):
    for g in ("GT", "noGT"):
        vals = [T2_ALLAVG[g][c][j]/100 for c in range(5)]
        rows = []
        for a, b in itertools.combinations(range(5), 2):
            r = pair(vals[a], vals[b]); r.update(pair=(names[a], names[b]), diff_pp=round(100*(vals[a]-vals[b]), 1)); rows.append(r)
        for key in ("d_min", "d_mid", "d_max"):
            rej = holm([r[key] for r in rows])
            for r, x in zip(rows, rej): r[key+"_holm"] = x
        out[f"{kind}_{g}"] = rows
# 쌍별 외 비교: GT 유무, 동적 대 정적, 관측 절제(표 3)
extra = {}
for kind, j in (("agent", 0), ("step", 1)):
    for c in (0, 3, 4):
        extra[f"{kind}_GT_vs_noGT_{names[c]}"] = dict(diff_pp=round(T2_ALLAVG["GT"][c][j]-T2_ALLAVG["noGT"][c][j], 1),
            **pair(T2_ALLAVG["GT"][c][j]/100, T2_ALLAVG["noGT"][c][j]/100))
    extra[f"{kind}_dynamic_vs_static_GT"] = dict(diff_pp=round(T2_ALLAVG["GT"][4][j]-T2_ALLAVG["GT"][3][j], 1),
        **pair(T2_ALLAVG["GT"][4][j]/100, T2_ALLAVG["GT"][3][j]/100))
    for m, d in T3.items():
        for k2 in ("no_meta", "no_input", "no_meta_input"):
            extra[f"{kind}_ablation_{m}_full_vs_{k2}"] = dict(diff_pp=round(100*(d["full"][j]-d[k2][j]), 1), **pair(d["full"][j], d[k2][j]))
out["extra"] = extra
# 에이전트 수준: 방법 대 최빈 유형 상수 기준선(60.4%, 고정 상수로 취급해 이항 정규 근사)
def one_sample(p, p0): 
    se = math.sqrt(p0*(1-p0)/n); return norm_p((p-p0)/se)
b0 = 0.604
out["vs_majority_const"] = {names[c]: dict(pct=T2_ALLAVG["GT"][c][0], p=one_sample(T2_ALLAVG["GT"][c][0]/100, b0)) for c in (0, 3, 4)}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "significance_check_results.json"), "w"), ensure_ascii=False, indent=1)
f = lambda x: f"{x:.3g}"
for k, rows in out.items():
    if k in ("extra", "vs_majority_const"): continue
    print(k)
    for r in rows: print("  ", r["pair"], r["diff_pp"], f(r["d_min"]), f(r["d_mid"]), f(r["d_max"]), "holm(min/mid/max):", r["d_min_holm"], r["d_mid_holm"], r["d_max_holm"])
print("extra")
for k, r in extra.items(): print("  ", k, r["diff_pp"], f(r["d_min"]), f(r["d_mid"]), f(r["d_max"]))
print(out["vs_majority_const"])
