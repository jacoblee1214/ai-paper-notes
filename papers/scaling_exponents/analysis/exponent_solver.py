"""표 1(abc 매개변수화 x 옵티마이저 x 정렬 가정)의 지수를 부록 B의 제약식에서 다시 유도한다.

입력: 논문 표 1의 (a, b, 논문 학습률 지수 c)를 손으로 옮긴 값(PDF 그림으로 눈 확인).
계산: 표 2(부록 B.12-B.15)의 안정성 제약을 격자(1/4 간격)에서 전수 탐색해 층별 최소 c(= 최대 안정 학습률)를 구한다.
      순수 산술이며 학습·모델이 없다. 수 초, 메모리 수 MB.
출력: exponent_solver_results.json
"""
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

OUT = Path(__file__).with_name("exponent_solver_results.json")

# 표 1 왼쪽: 파라미터 곱 n^-a, 초기 표준편차 n^-b (초기 분산 n^-2b), 순서 (임베딩, 은닉, 읽기)
PARAMS = {
    "standard": dict(a=(F(0), F(0), F(0)), b=(F(0), F(1, 2), F(1, 2))),
    "ntk": dict(a=(F(0), F(1, 2), F(1, 2)), b=(F(0), F(0), F(0))),
    "mup": dict(a=(F(-1, 2), F(0), F(1, 2)), b=(F(1, 2), F(1, 2), F(1, 2))),
    "meanfield": dict(a=(F(0), F(1, 2), F(1)), b=(F(0), F(0), F(0))),
}
# 표 1 기울기 열: 기울기 크기 n^-g (논문 값)
GRAD_TABLE = {
    "standard": (F(1, 2), F(1, 2), F(0)),
    "ntk": (F(1, 2), F(1), F(1, 2)),
    "mup": (F(1, 2), F(1), F(1, 2)),
    "meanfield": (F(1), F(3, 2), F(1)),
}
# 표 1 가운데·오른쪽: 학습률 n^-c 의 c (임베딩, 은닉, 읽기). sqrt(n) -> c=-1/2, 1/sqrt(n) -> 1/2, n^1.5 -> -3/2
h = F(1, 2)
LR_TABLE = {
    ("sgd", "full"): {"standard": (-h, h, F(1)), "ntk": (-h, -h, F(0)), "mup": (F(0), F(0), F(0)), "meanfield": (F(-1), F(-1), F(-1))},
    ("adam", "full"): {"standard": (F(0), F(1), F(1)), "ntk": (F(0), h, h), "mup": (h, F(1), h), "meanfield": (F(0), h, F(0))},
    ("adafactor", "full"): {"standard": (F(0), h, h), "ntk": (F(0), h, h), "mup": (F(0), h, F(0)), "meanfield": (F(0), h, F(0))},
    ("sgd", "none"): {"standard": (-h, F(0), h), "ntk": (-h, F(-1), -h), "mup": (F(0), -h, F(0)), "meanfield": (F(-1), F(-3, 2), F(-1))},
    ("adam", "none"): {"standard": (F(0), h, h), "ntk": (F(0), F(0), F(0)), "mup": (h, h, F(0)), "meanfield": (F(0), F(0), -h)},
    ("adafactor", "none"): {k: (F(0), F(0), F(0)) for k in PARAMS},
}
ALIGN = {  # alpha = u (임베딩 제외 층), omega
    "full": dict(alpha=F(1), u=F(1), omega=h),
    "none": dict(alpha=h, u=h, omega=h),
    "prior": dict(alpha=F(1), u=F(1), omega=h, omega_readout=F(1)),  # Yang & Hu 가정
}
GRID = [F(k, 4) for k in range(-12, 13)]  # c in [-3, 3], 간격 1/4
NHID = 2  # 은닉 층 수 (같은 c 공유). 재귀 r 전파 확인용


def constraints(opt, par, c, al, gfun=min):
    """c=(c_emb, c_hid, c_ro). 반환: (모든 제약 >= 0 인가, r_L, 위반 목록)."""
    a, b = PARAMS[par]["a"], PARAMS[par]["b"]
    aR, bR = a[2], b[2]
    alpha, u, om = al["alpha"], al["u"], al["omega"]
    om_R = al.get("omega_readout", om)
    cE, cH, cR = c
    ok = True
    viol = []

    def req(name, val):
        nonlocal ok
        if val < 0:
            ok = False
            viol.append(name)

    # 초기화 시점 안정성: a1+b1=0, a+b=1/2, aR+bR>=1/2 (제약이 아니라 표의 전제)
    assert a[0] + b[0] == 0 and a[1] + b[1] == F(1, 2)
    req("init_readout", aR + bR - F(1, 2))
    # SGD 두 번째 갱신 이후 기울기 지수 (B.13). 논문 본문 식은 max, 표 1과 맞는 것은 min (아래 설명)
    gmax = gfun(aR + bR, 2 * aR + cR)
    # 임베딩
    if opt == "sgd":
        r1 = gmax + 2 * a[0] + cE
    elif opt == "adam":
        r1 = a[0] + cE
    else:
        r1 = cE
    req("emb_r1", r1)
    r_prev = r1
    for _ in range(NHID):
        aH = a[1]
        if opt == "sgd":
            t2 = gmax + 2 * aH + cH - alpha
            t3 = gmax + 2 * aH + cH + r_prev - u
        elif opt == "adam":
            t2 = aH + cH - alpha
            t3 = aH + cH + r_prev - u
        else:
            t2 = F(1, 2) + cH - alpha
            t3 = F(1, 2) + cH + r_prev - u
        t1 = F(1, 2) + r_prev - om
        r_new = min(t1, t2, t3)
        req("hid_r", r_new)
        r_prev = r_new
    rL = r_prev
    # 읽기 층 (logits)
    if opt == "sgd":
        l2 = 2 * aR + cR - alpha
        l3 = 2 * aR + cR + rL - u
    elif opt == "adam":
        l2 = aR + cR - alpha
        l3 = aR + cR + rL - u
    else:
        l2 = aR + bR + cR - alpha
        l3 = aR + bR + cR + rL - u
    l1 = aR + bR + rL - om_R
    req("ro_w", l1)
    req("ro_dz", l2)
    req("ro_u", l3)
    if opt == "adafactor":
        for name, cc in zip(("cE", "cH", "cR"), c):
            req("c_nonneg_" + name, cc)
    return ok, rL, viol


def solve(opt, par, al, gfun=min):
    feas = []
    for c in itertools.product(GRID, repeat=3):
        ok, rL, _ = constraints(opt, par, c, al, gfun)
        if ok:
            feas.append((c, rL))
    if not feas:
        return None
    # 특징 학습(r_L = 0)을 주는 점들 가운데 층별 최소 c. 없으면 전체 가능 집합에서 최소
    fl = [(c, r) for c, r in feas if r == 0]
    base = fl if fl else feas
    # SGD는 읽기 층 c_R이 다른 층의 기울기 크기에 들어가 가능 집합의 극소점이 하나가 아니다.
    # 임베딩, 은닉, 읽기 순으로 사전식 최소를 택한다(표 1의 선택과 같은 규칙, 아래에서 확인).
    cmin = min((c for c, _ in base))
    ok_min, rL_min, _ = constraints(opt, par, cmin, al, gfun)
    rL_best = min(r for _, r in feas)
    pts = [c for c, _ in base]
    pareto = [c for c in pts if not any(d != c and all(d[i] <= c[i] for i in range(3)) for d in pts)]
    return dict(n_pareto=len(pareto), cmin=cmin, cmin_feasible=ok_min, rL_at_cmin=rL_min, rL_best_over_feasible=rL_best, n_feasible=len(feas))


def fr(x):
    return str(x)


def main():
    res = {"table1_rederivation": [], "prior_work": [], "equivalence": [], "gradient_column": []}
    mismatches = 0
    for (opt, al_name), rows in LR_TABLE.items():
        for par in PARAMS:
            s = solve(opt, par, ALIGN[al_name])
            paper = rows[par]
            match = s is not None and s["cmin"] == paper
            mismatches += (not match)
            res["table1_rederivation"].append(dict(
                optimizer=opt, alignment=al_name, parameterization=par,
                derived_c=[fr(x) for x in s["cmin"]], paper_c=[fr(x) for x in paper],
                match=match, n_pareto_minimal_points=s["n_pareto"], cmin_feasible=s["cmin_feasible"], r_L=fr(s["rL_at_cmin"])))
    # 논문 본문 식(max)으로 풀면 SGD 행이 표 1과 맞는가
    res["sgd_with_max_formula"] = []
    for al_name in ("full", "none"):
        for par in PARAMS:
            s = solve("sgd", par, ALIGN[al_name], gfun=max)
            res["sgd_with_max_formula"].append(dict(
                alignment=al_name, parameterization=par, derived_c=[fr(x) for x in s["cmin"]],
                paper_c=[fr(x) for x in LR_TABLE[("sgd", al_name)][par]],
                match=s["cmin"] == LR_TABLE[("sgd", al_name)][par], cmin_feasible=s["cmin_feasible"]))
    res["n_cells"] = len(res["table1_rederivation"]) * 3
    res["n_rows_mismatch"] = mismatches

    # 선행 연구 가정(alpha=1, omega_L+1=1)에서 특징 학습(r_L = 0) 가능한가
    for opt in ("sgd", "adam", "adafactor"):
        for par in PARAMS:
            s = solve(opt, par, ALIGN["prior"])
            s2 = solve(opt, par, ALIGN["full"])
            res["prior_work"].append(dict(
                optimizer=opt, parameterization=par,
                min_rL_prior=fr(s["rL_best_over_feasible"]) if s else None,
                min_rL_omega_half=fr(s2["rL_best_over_feasible"]) if s2 else None,
                feature_learning_prior=(s is not None and s["rL_best_over_feasible"] == 0),
                feature_learning_omega_half=(s2 is not None and s2["rL_best_over_feasible"] == 0)))
    # 선행 가정에서 muP·MFP의 최대 학습률 지수는 omega 완화와 같은가 (논문 주장)
    same = []
    for opt in ("sgd", "adam"):
        for par in ("mup", "meanfield"):
            s = solve(opt, par, ALIGN["prior"])
            s2 = solve(opt, par, ALIGN["full"])
            same.append(dict(optimizer=opt, parameterization=par, same_cmin=s["cmin"] == s2["cmin"]))
    res["prior_vs_relaxed_mup_mfp"] = [dict(x) for x in same]

    # 기울기 열: g_l = a_l + a_R + b_R (l<=L), g_R = a_R
    for par, p in PARAMS.items():
        a, b = p["a"], p["b"]
        g = (a[0] + a[2] + b[2], a[1] + a[2] + b[2], a[2])
        res["gradient_column"].append(dict(parameterization=par, derived=[fr(x) for x in g],
                                           paper=[fr(x) for x in GRAD_TABLE[par]], match=g == GRAD_TABLE[par]))

    # 동치류: (a,b)->(a+th, b-th), c -> c-2th (SGD) / c-th (Adam) / c (Adafactor)
    shift = {"sgd": 2, "adam": 1, "adafactor": 0}
    pairs = [("standard", "ntk", (F(0), h, h)), ("mup", "meanfield", (h, h, h))]
    for (opt, al_name), rows in LR_TABLE.items():
        for p1, p2, th in pairs:
            pred = tuple(c - shift[opt] * t for c, t in zip(rows[p1], th))
            res["equivalence"].append(dict(optimizer=opt, alignment=al_name, pair=f"{p1}->{p2}",
                                           predicted=[fr(x) for x in pred], table=[fr(x) for x in rows[p2]],
                                           match=pred == rows[p2]))
    # (a,b)도 같은 이동인지
    for p1, p2, th in pairs:
        a1, b1 = PARAMS[p1]["a"], PARAMS[p1]["b"]
        a2, b2 = PARAMS[p2]["a"], PARAMS[p2]["b"]
        ok = all(a1[i] + th[i] == a2[i] and b1[i] - th[i] == b2[i] for i in range(3))
        res["equivalence"].append(dict(pair=f"{p1}->{p2}", ab_shift_matches=ok))
    res["equivalence_all_match"] = all(r.get("match", r.get("ab_shift_matches")) for r in res["equivalence"])
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))

    print("표 1 재유도: 불일치 행", mismatches, "/", len(res["table1_rederivation"]))
    for r in res["table1_rederivation"]:
        if not r["match"]:
            print("  불일치", r)
    print("SGD를 max 식으로 풀면 일치 행:", sum(r["match"] for r in res["sgd_with_max_formula"]), "/ 8")
    print("극소점이 2개 이상인 셀:", [(r["optimizer"], r["alignment"], r["parameterization"], r["n_pareto_minimal_points"]) for r in res["table1_rederivation"] if r["n_pareto_minimal_points"] > 1])
    print("기울기 열 일치:", all(r["match"] for r in res["gradient_column"]))
    print("동치류 일치:", res["equivalence_all_match"])
    for r in res["prior_work"]:
        print(r["optimizer"], r["parameterization"], "선행가정 r_L 최소", r["min_rL_prior"],
              "| omega=1/2 r_L 최소", r["min_rL_omega_half"])
    print("선행 대 완화 muP/MFP 같은 c:", [x["same_cmin"] for x in same])


if __name__ == "__main__":
    main()
