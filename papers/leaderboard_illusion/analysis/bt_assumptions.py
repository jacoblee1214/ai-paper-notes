"""BT 가정 위반(퇴출·연결성) 시뮬레이션의 결정적 재검토. 난수 없음.
A) 그림 15 희소 비교 그래프: 그림에 인쇄된 승수로 BT 최대우도를 직접 적합(작은 로지스틱, 성분별 평균 0 식별)
   - 그래프가 둘로 나뉘어 있음(연결 성분 {A,B,D,E}와 {C,F,G})을 확인하고 성분 간 순위가 임의 이동으로 바뀜을 보임
B) 그림 14 + 표 7·8: 기대 승수(무한 표본 극한)로 BT 적합. 단계별 과제 비율을 격자로 훑어
   논문이 보인 순위(퇴출 없음 A,B,D,C / 퇴출 있음 B,A,C,D)가 어느 범위에서 나오는지 확인
실행: python3 -I analysis/bt_assumptions.py
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize

HERE = Path(__file__).resolve().parent
out = {}
ALPHA = math.log(10) / 400


def fit_bt(models, wins, ridge=1e-9):
    """wins[(i,j)] = i가 j를 이긴 (기대) 횟수. 소량 능형으로 성분별 평균 0 해를 고른다."""
    idx = {m: k for k, m in enumerate(models)}
    pairs = [(idx[i], idx[j], w) for (i, j), w in wins.items()]

    def f(b):
        v = ridge * float(b @ b)
        g = 2 * ridge * b
        for i, j, w in pairs:
            d = b[i] - b[j]
            v += w * np.logaddexp(0, -d)
            s = 1 / (1 + math.exp(d))  # sigmoid(-d)
            g[i] -= w * s
            g[j] += w * s
        return v, g

    r = optimize.minimize(f, np.zeros(len(models)), jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "maxiter": 2000})
    return {m: float(r.x[idx[m]]) for m in models}


def ranks(beta):
    order = sorted(beta, key=lambda m: -beta[m])
    return order


# ---------------- A) 그림 15 희소 그래프
true = {"A": 1450, "B": 1390, "C": 1250, "D": 1200, "E": 1101, "F": 1150, "G": 1000}
# (i, j, i의 승, j의 승): 그림 15 왼쪽 그래프 라벨을 300 dpi로 확대해 읽음
edges = [("A", "B", 266, 171), ("A", "E", 255, 32), ("D", "E", 273, 153),
         ("C", "G", 362, 81), ("F", "G", 291, 116)]
tot = sum(a + b for _, _, a, b in edges)
out["A_total_battles"] = tot
chk = []
for i, j, a, b in edges:
    n = a + b
    p = 1 / (1 + math.exp(-ALPHA * (true[i] - true[j])))  # 식 (2), alpha=ln10/400 가정
    z = (a - n * p) / math.sqrt(n * p * (1 - p))
    chk.append({"edge": f"{i}-{j}", "n": n, "obs_i_win_frac": a / n, "expected": p, "z": z})
out["A_edge_check_alpha_ln10_over_400"] = chk
wins = {}
for i, j, a, b in edges:
    wins[(i, j)] = a
    wins[(j, i)] = b
models = list("ABCDEFG")
beta = fit_bt(models, wins)
out["A_beta_component_mean_zero"] = beta
out["A_rank_component_mean_zero"] = ranks(beta)
out["A_paper_disconnected_rank"] = ["A", "B", "C", "F", "D", "G", "E"]
# 연결 성분
comp = {"A": 0, "B": 0, "D": 0, "E": 0, "C": 1, "F": 1, "G": 1}
out["A_components"] = [["A", "B", "D", "E"], ["C", "F", "G"]]
# 성분 2 전체를 delta만큼 옮길 때 나올 수 있는 순위 (우도는 변하지 않음)
seen = {}
for delta in np.arange(-6, 6.01, 0.05):
    b2 = {m: beta[m] + (delta if comp[m] else 0) for m in models}
    seen.setdefault("".join(ranks(b2)), []).append(round(float(delta), 2))
out["A_orders_reachable_by_shift"] = {k: [min(v), max(v)] for k, v in seen.items()}
# 우도 불변 확인
def nll(b):
    return sum(w * math.log(1 + math.exp(-(b[i] - b[j]))) for (i, j), w in wins.items())
out["A_nll_invariant_to_shift"] = [nll(beta), nll({m: beta[m] + (3.0 if comp[m] else 0) for m in models})]
# 성분 안 간격의 표준오차(피셔 정보): 성분 {A,B,D,E}에서 A-B 간격, D-E 간격
def se_gap(i, j, members):
    k = {m: t for t, m in enumerate(members)}
    I = np.zeros((len(members), len(members)))
    for (a, b), w in wins.items():
        if a in k and b in k and a < b:
            n = w + wins[(b, a)]
            p = 1 / (1 + math.exp(-(beta[a] - beta[b])))
            v = n * p * (1 - p)
            I[k[a], k[a]] += v; I[k[b], k[b]] += v; I[k[a], k[b]] -= v; I[k[b], k[a]] -= v
    Ip = np.linalg.pinv(I)
    c = np.zeros(len(members)); c[k[i]] = 1; c[k[j]] = -1
    return math.sqrt(float(c @ Ip @ c)) / ALPHA  # Elo 단위
out["A_se_gap_elo"] = {"A-B": se_gap("A", "B", list("ABDE")), "D-E": se_gap("D", "E", list("ABDE")),
                        "C-F": se_gap("C", "F", list("CFG")), "F-G": se_gap("F", "G", list("CFG"))}
out["A_true_gap_elo"] = {"A-B": 60, "D-E": 99, "C-F": 100, "F-G": 150}

# ---------------- B) 그림 14, 표 7·8
M4 = list("ABCD")
# P[task][(i,j)] = (i 승, j 승, 무승부)
T1 = {("A", "B"): (0.4, 0.5, 0.1), ("A", "C"): (0.4, 0.6, 0), ("A", "D"): (0.6, 0.4, 0),
      ("B", "C"): (0.7, 0.3, 0), ("B", "D"): (0.9, 0.1, 0), ("C", "D"): (0.7, 0.3, 0)}
T2 = {("A", "B"): (0.5, 0.3, 0.2), ("A", "C"): (0.5, 0.3, 0.2), ("A", "D"): (0.8, 0.2, 0),
      ("B", "C"): (0.6, 0.4, 0), ("B", "D"): (0.2, 0.8, 0), ("C", "D"): (0.1, 0.9, 0)}
# 표 7의 읽는 법: 행 모델이 열 모델을 이길 확률. 행 B 열 A=0.5, 행 A 열 B=0.4, 무승부 0.1 -> 합 1.0 확인
chk7 = {}
for tname, T in (("T1", T1), ("T2", T2)):
    chk7[tname] = {f"{i}{j}": round(sum(v), 10) for (i, j), v in T.items()}
out["B_table_row_sums"] = chk7


def expected_wins(share1, pairs, n_per_pair):
    w = {}
    for (i, j) in pairs:
        a1, b1, t1 = T1[(i, j)]
        a2, b2, t2 = T2[(i, j)]
        pa = share1 * (a1 + t1 / 2) + (1 - share1) * (a2 + t2 / 2)
        pb = share1 * (b1 + t1 / 2) + (1 - share1) * (b2 + t2 / 2)
        w[(i, j)] = w.get((i, j), 0) + n_per_pair * pa
        w[(j, i)] = w.get((j, i), 0) + n_per_pair * pb
    return w


def merge(*ws):
    r = {}
    for w in ws:
        for k, v in w.items():
            r[k] = r.get(k, 0) + v
    return r


allp = list(itertools.combinations(M4, 2))
abc = list(itertools.combinations("ABC", 2))


def scen(s1, s2):
    p1 = expected_wins(s1, allp, 1000 / 6)
    p2_all = expected_wins(s2, allp, 1000 / 6)
    p2_dep = expected_wins(s2, abc, 1000 / 3)
    I = fit_bt(M4, merge(p1, p2_all))
    II_w = merge(p1, p2_dep)
    II = fit_bt(M4, II_w)
    truth_now = fit_bt(M4, p2_all)  # 현재(2단계) 분포에서의 기대 순위
    return ranks(I), ranks(II), ranks(truth_now)


# 그림 14 왼쪽 막대에서 읽은 대략 값: 1단계 과제1 비율 평균 약 0.75, 2단계 약 0.3
ref = scen(0.75, 0.30)
out["B_reference_s1_0.75_s2_0.30"] = {"I_no_dep": ref[0], "II_dep": ref[1], "truth_phase2_mix": ref[2]}
paper_I, paper_II = list("ABDC"), list("BACD")  # 그림 14 오른쪽: 퇴출 없음 A1 B2 D3 C4, 퇴출 있음 B1 A2 C3 D4
grid = {}
hit = both = 0
cnt = 0
for s1 in np.arange(0.5, 1.001, 0.05):
    for s2 in np.arange(0.0, 0.5001, 0.05):
        r = scen(float(s1), float(s2))
        cnt += 1
        a, b = r[0] == paper_I, r[1] == paper_II
        hit += a and b
        grid[f"{s1:.2f},{s2:.2f}"] = ["".join(r[0]), "".join(r[1]), "".join(r[2])]
out["B_grid_points"] = cnt
out["B_grid_matching_both_paper_orders"] = hit
out["B_grid_I_matches"] = sum(v[0] == "".join(paper_I) for v in grid.values())
out["B_grid_II_matches"] = sum(v[1] == "".join(paper_II) for v in grid.values())
out["B_grid_truth_equals_I"] = sum(v[2] == v[0] for v in grid.values())
out["B_grid_truth_equals_II"] = sum(v[2] == v[1] for v in grid.values())
out["B_grid"] = grid
(HERE / "bt_assumptions_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for k in out:
    if k != "B_grid":
        print(k, json.dumps(out[k], ensure_ascii=False)[:700])
