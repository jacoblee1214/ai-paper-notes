"""표 1 인쇄값의 내적 정합: (1) Trap = Oracle - Selected 항등식, (2) 인쇄 Δ 열 재계산, (3) 셀마다 분모(과제 수) 역추정.
표준 라이브러리만. 입력은 table_data.py의 전사값."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import T1, T1_DELTA

def fits(v, n):
    k = round(v * n / 100)
    return abs(100 * k / n - v) <= 0.0051, k

def n_candidates(sel, orc, trap, lo=100, hi=400):
    """sel, orc, trap 세 값이 같은 정수 k 구조(k_trap = k_orc - k_sel)로 모두 설명되는 n."""
    out = []
    for n in range(lo, hi + 1):
        ok1, ks = fits(sel, n); ok2, ko = fits(orc, n); ok3, kt = fits(trap, n)
        if ok1 and ok2 and ok3 and ko - ks == kt:
            out.append(n)
    return out

res = {"identity": [], "delta_check": [], "implied_n": []}
# (1) 항등식 Trap = Oracle - Selected (인쇄값 반올림 허용 0.011)
max_dev = 0
for r in T1:
    ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
    for cond, s, o, t in (("base", sb, ob, tb), ("false", sf, of, tf)):
        dev = round(o - s - t, 3)
        max_dev = max(max_dev, abs(dev))
        res["identity"].append({"cell": f"{ds}/{mo}", "cond": cond, "oracle_minus_selected": round(o - s, 2), "trap": t, "dev": dev})
res["identity_max_abs_dev"] = max_dev
# (2) 인쇄 Δ 열
bad = []
for r, d in zip(T1, T1_DELTA):
    ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
    calc = (round(pf - pb, 2), round(sf - sb, 2), round(of - ob, 2), round(tf - tb, 2))
    diffs = [round(c - p, 2) for c, p in zip(calc, d)]
    res["delta_check"].append({"cell": f"{ds}/{mo}", "printed": d, "recomputed": calc, "diff": diffs})
    if any(abs(x) > 0.011 for x in diffs): bad.append((f"{ds}/{mo}", diffs))
res["delta_mismatch"] = bad
# (3) 분모 역추정
for r in T1:
    ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
    nb = n_candidates(sb, ob, tb); nf = n_candidates(sf, of, tf)
    row = {"cell": f"{ds}/{mo}", "n_base_options": nb[:6], "n_false_options": nf[:6]}
    # 가장 작은 현실적 n(<=200)에서 Pass@1이 k/n으로 설명되는지
    def pass_ok(v, opts):
        return {n: fits(v, n)[0] for n in opts if n <= 200}
    row["pass_base_fits_n"] = pass_ok(pb, nb)
    row["pass_false_fits_n"] = pass_ok(pf, nf)
    res["implied_n"].append(row)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recount_tables_results.json"), "w"), ensure_ascii=False, indent=1)
print("항등식 최대 편차(%p):", max_dev)
print("인쇄 Δ와 불일치:", bad)
for x in res["implied_n"]:
    print(x["cell"], "n_base", x["n_base_options"][:3], "n_false", x["n_false_options"][:3], "pass_b", x["pass_base_fits_n"], "pass_f", x["pass_false_fits_n"])
