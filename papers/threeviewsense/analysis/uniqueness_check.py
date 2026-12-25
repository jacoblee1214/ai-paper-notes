"""부록 A 정리 A.2(세 시점 유일성) 전수 검산.

H는 R x C 높이 격자. 세 시점 V(H) = (점유 {H>0}, 열 최댓값 M^c, 행 최댓값 M^r).
정리 A.2: H가 V(H)로 유일하게 정해짐 <=> 점유된 모든 칸이 식 (7)을 만족.
작은 격자를 모두 나열해 (a) 정리의 양방향, (b) 공식 생성기(get_conflicts 논리)와의 일치,
(c) 식 (7)을 어기지만 합계(블록 수)는 유일한 격자의 비율을 센다. 무작위 없음.
실행: tools/memguard.sh 1024 python -I analysis/uniqueness_check.py
"""
import itertools
import json
import os
from collections import defaultdict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uniqueness_check_results.json")


def views(g, R, C):
    occ = tuple(tuple(1 if v > 0 else 0 for v in row) for row in g)
    colmax = tuple(max(g[r][c] for r in range(R)) for c in range(C))
    rowmax = tuple(max(g[r]) for r in range(R))
    return occ, colmax, rowmax


def eq7(g, R, C):
    """논문 식 (7). O^c: 같은 열의 다른 칸 최댓값, O^r: 같은 행의 다른 칸 최댓값."""
    colmax = [max(g[r][c] for r in range(R)) for c in range(C)]
    rowmax = [max(g[r]) for r in range(R)]
    for r in range(R):
        for c in range(C):
            h = g[r][c]
            if h == 0:
                continue
            oc = max([g[rr][c] for rr in range(R) if rr != r] or [0])
            orr = max([g[r][cc] for cc in range(C) if cc != c] or [0])
            ok = (h == 1 and (colmax[c] == 1 or rowmax[r] == 1)) or (h > 1 and (h > oc or h > orr))
            if not ok:
                return False
    return True


def generator_rule(g, R, C):
    """공식 Block_gen_large.get_conflicts 와 같은 논리(행/열 최댓값과 그 개수)."""
    rmax = [max(row) for row in g]
    rcnt = [row.count(m) for row, m in zip(g, rmax)]
    cmax = [max(g[r][c] for r in range(R)) for c in range(C)]
    ccnt = [sum(1 for r in range(R) if g[r][c] == cmax[c]) for c in range(C)]
    for r in range(R):
        for c in range(C):
            v = g[r][c]
            if v == 0:
                continue
            if v == 1:
                ok = rmax[r] == 1 or cmax[c] == 1
            else:
                ok = (v == rmax[r] and rcnt[r] == 1) or (v == cmax[c] and ccnt[c] == 1)
            if not ok:
                return False
    return True


def run(R, C, H):
    classes = defaultdict(list)
    cfgs = []
    for flat in itertools.product(range(H + 1), repeat=R * C):
        g = [list(flat[i * C:(i + 1) * C]) for i in range(R)]
        key = views(g, R, C)
        classes[key].append(sum(flat))
        cfgs.append((flat, key))
    total = len(cfgs)
    unique_cfg = 0
    thm_mismatch = 0
    gen_mismatch = 0
    eq7_true = 0
    eq7_false_but_count_unique = 0
    eq7_false = 0
    ex = None
    for flat, key in cfgs:
        g = [list(flat[i * C:(i + 1) * C]) for i in range(R)]
        uniq = len(classes[key]) == 1
        e7 = eq7(g, R, C)
        gr = generator_rule(g, R, C)
        unique_cfg += uniq
        if uniq != e7:
            thm_mismatch += 1
            if ex is None:
                ex = {"grid": g, "unique": uniq, "eq7": e7}
        if e7 != gr:
            gen_mismatch += 1
        if e7:
            eq7_true += 1
        else:
            eq7_false += 1
            if len(set(classes[key])) == 1:
                eq7_false_but_count_unique += 1
    return {"R": R, "C": C, "Hmax": H, "configs": total, "unique_by_views": unique_cfg,
            "eq7_true": eq7_true, "thm_mismatch": thm_mismatch, "generator_vs_eq7_mismatch": gen_mismatch,
            "eq7_false": eq7_false, "eq7_false_but_total_unique": eq7_false_but_count_unique,
            "first_mismatch": ex}


def fig1_example():
    # 그림 1: 앞 [3,1,1], 왼쪽 [3,1,1], 위 점유 [[1,0,1],[0,0,1],[0,1,1]] -> 정답 7
    occ = [[1, 0, 1], [0, 0, 1], [0, 1, 1]]
    front, left = [3, 1, 1], [3, 1, 1]
    sols = []
    for flat in itertools.product(range(4), repeat=9):
        g = [list(flat[i * 3:(i + 1) * 3]) for i in range(3)]
        if [[1 if v > 0 else 0 for v in row] for row in g] != occ:
            continue
        if [max(g[r][c] for r in range(3)) for c in range(3)] != front:
            continue
        if [max(row) for row in g] != left:
            continue
        sols.append((g, sum(flat)))
    return {"num_configs": len(sols), "totals": sorted({s[1] for s in sols}), "grids": [s[0] for s in sols]}


if __name__ == "__main__":
    res = {"3x3_H3": run(3, 3, 3), "2x4_H3": run(2, 4, 3), "3x4_H2": run(3, 4, 2), "fig1_example": fig1_example()}
    with open(OUT, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: (v if k == "fig1_example" else {kk: vv for kk, vv in v.items() if kk != "first_mismatch"}) for k, v in res.items()}, ensure_ascii=False, indent=1))
