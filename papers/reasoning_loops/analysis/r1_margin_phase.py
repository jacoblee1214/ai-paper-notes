"""R1: (a) 4절 margin 걷기의 정확한 계산(이전 방문 집합 32 상태 흡수 연쇄 + 방문 횟수 DP),
(b) 3절 마르코프 학생의 (n, p, 탐험) 위상도. 모두 표집 없는 닫힌 계산이고 numpy만 쓴다.

가정(논문 4절): 뿌리의 자식 n개, 정답 1개, 오답 팔 n-1개. 실패한 시도는 (S, R, 팔 4노드) 6토큰이고 정답 시도도 6토큰이다.
margin m: 방문한 자식은 확률 1/n - m(한 번만 깎음), 깎은 질량 k*m을 아직 안 간 n-k개에 균등 분배(k = 지금까지 방문한 자식 수).
응답 예산 133토큰 -> 최대 22번 시도. 실행: OMP_NUM_THREADS=1 python3 analysis/r1_margin_phase.py
"""
import json, itertools, re
from pathlib import Path
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
R = {}
N_ARMS, TOK, BUD = 5, 6, 133
ATT = BUD // TOK  # 22


def root_probs(n, m, visited_mask):
    """visited_mask: 길이 n 불리언(정답 팔 포함). 뿌리에서 각 자식을 고를 확률."""
    k = int(sum(visited_mask))
    if k == 0:
        return np.full(n, 1 / n)
    if k == n:
        return np.full(n, 1 / n)  # 모든 자식을 방문한 뒤는 논문에 정의 없음 - 쓰이지 않음(정답이 있으면 그 전에 끝남)
    p = np.empty(n)
    for i in range(n):
        p[i] = 1 / n - m if visited_mask[i] else 1 / n + k * m / (n - k)
    return p


def temper(p, tau):
    if tau == 0:
        w = (np.isclose(p, p.max())).astype(float)
    else:
        w = p ** (1 / tau)
    return w / w.sum()


# ---- (a1) 32 상태 흡수 연쇄: 상태 = 방문한 팔 집합(정답 팔 = 인덱스 0, 정답에 도달하면 흡수) ----
def chain_32(n, m, tau):
    """tau=None이면 교사(완벽 학습기) 분포 그대로. 반환: 기대 시도 수(무제한), 22번 안에 성공할 확률."""
    states = [s for s in itertools.product([0, 1], repeat=n) if s[0] == 0]  # 정답 팔 미방문 상태 2^(n-1)=16개 + 흡수
    idx = {s: i for i, s in enumerate(states)}
    A = len(states)
    Q = np.zeros((A, A)); absorb = np.zeros(A)
    for s in states:
        p = root_probs(n, m, s)
        if tau is not None:
            p = temper(p, tau)
        for j in range(n):
            if j == 0:
                absorb[idx[s]] += p[j]
            else:
                t = list(s); t[j] = 1
                Q[idx[s], idx[tuple(t)]] += p[j]
    start = idx[tuple([0] * n)]
    Nf = np.linalg.inv(np.eye(A) - Q)
    exp_att = Nf.sum(1)[start]
    v = np.zeros(A); v[start] = 1; succ = 0.0
    for _ in range(ATT):
        succ += (v * absorb).sum(); v = v @ Q
    return exp_att, succ, A + 1  # 흡수 상태 포함 총 2^(n-1)+1 ... n=5: 16+1; 전체 부분집합 32 = 정답 포함 16개 추가


def chain_stats(n, m, tau):
    """방문 횟수 DP: 오답 팔 n-1개의 방문 횟수(정렬 튜플)를 상태로 시도 22번까지. 기대 길이, 성공률, 기대 looping count."""
    cur = {tuple([0] * (n - 1)): 1.0}
    exp_len = 0.0; succ = 0.0; loop = 0.0
    for t in range(1, ATT + 1):
        nxt = {}
        for cnt, pr in cur.items():
            mask = [0] + [1 if c > 0 else 0 for c in cnt]
            p = root_probs(n, m, mask)
            if tau is not None:
                p = temper(p, tau)
            # 정답 팔: 성공, 길이 TOK*t, 루핑 = max(최대 오답 횟수, 1)
            g = pr * p[0]
            if g > 0:
                succ += g; exp_len += g * TOK * t; loop += g * max(max(cnt), 1)
            for j in range(n - 1):
                if p[j + 1] == 0:
                    continue
                c2 = list(cnt); c2[j] += 1; c2 = tuple(sorted(c2))
                nxt[c2] = nxt.get(c2, 0.0) + pr * p[j + 1]
        cur = nxt
    fail = sum(cur.values())
    for cnt, pr in cur.items():
        exp_len += pr * TOK * ATT; loop += pr * max(cnt)
    return {"exp_len": exp_len, "acc": succ, "fail": fail, "looping_count": loop}


sanity = {"m0_tau1_perfect": chain_stats(N_ARMS, 0.0, 1.0), "paper_m0": {"teacher_len": 29.92, "learned_len_tau1": 29.56, "loop_positive_T_about": 2.1}}
R["sanity"] = sanity
ea0, s0, _ = chain_32(N_ARMS, 0.0, None)
R["chain32_m0"] = {"expected_attempts": ea0, "expected_len_unbounded": TOK * ea0, "acc_22": s0, "closed_form_len": 30}

margins = [0.0, 0.05, 0.1, 0.15, 0.19]
R["teacher_by_margin"] = {}
for m in margins:
    ea, sc, _ = chain_32(N_ARMS, m, None)
    st = chain_stats(N_ARMS, m, 1.0)
    R["teacher_by_margin"][str(m)] = {"expected_attempts": ea, "expected_len_unbounded": TOK * ea, "acc_22_attempts": sc,
                                      "len_budget133": st["exp_len"], "looping_count_budget133": st["looping_count"]}
# 완벽 학습기(margin 0.1 교사를 정확히 배운 학생)에 온도를 적용
R["perfect_student_m0.1_by_tau"] = {}
for tau in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
    st = chain_stats(N_ARMS, 0.1, tau)
    R["perfect_student_m0.1_by_tau"][str(tau)] = {k: round(v, 4) for k, v in st.items()}
R["perfect_student_m0_by_tau"] = {str(t): {k: round(v, 4) for k, v in chain_stats(N_ARMS, 0.0, t).items()} for t in (0.2, 0.6, 1.0)}
# 음의 margin(부록 E의 "하드니스가 만드는 음의 margin"): 방문한 자식을 오히려 더 높게 -> 탐욕이 재방문
R["negative_margin_greedy"] = {}
for m in (-0.02, -0.05, -0.1):
    p = root_probs(N_ARMS, m, [0, 1, 0, 0, 0])
    R["negative_margin_greedy"][str(m)] = {"visited_prob": p[1], "unvisited_prob": p[0], "greedy_revisits": bool(p[1] > p[0])}
    # 첫 오답 팔 이후 탐욕은 항상 그 팔을 다시 고른다 -> 정답이 그 팔이면 불가능, 아니면 무한 루프(예산 소진)
    R["negative_margin_greedy"][str(m)]["acc_if_first_pick_random"] = 1 / N_ARMS

# ---- (a2) 4절 토이(80.46% 지속)의 예산 민감도: 기존 V=21 대 22 ----
from scipy.optimize import brentq
def toy_greedy_acc(rho, V, n=5):
    ps, pw = 1 / n, 1 - 1 / n
    for _ in range(V - 1):
        ps += pw * (1 - rho) / (n - 1); pw = pw * (rho + (1 - rho) * (n - 2) / (n - 1))
    return ps
R["toy_persistence_budget_check"] = {str(V): {"toy_acc_at_rho_0.8046": toy_greedy_acc(0.8046, V),
                                               "rho_needed_for_0.4443": brentq(lambda r: toy_greedy_acc(r, V) - 0.4443, 0.5, 0.9999)} for V in (21, 22)}

# ---- (b) 3절 마르코프 학생 위상도 ----
src = open(HERE / "loops_checks.py", encoding="utf-8").read()
blk = src[src.index("def build("):src.index("def root_reset_rate")]
ns = {"np": np}; exec(blk, ns)
build, length_acc, temper_g = ns["build"], ns["length_acc"], ns["temper"]

def boundary(n, p): return p > (1 - p) / n  # 마르코프 학생이 탐욕으로 뿌리에서 reset을 고르는가
ns_list = [2, 3, 4, 5, 6, 8, 10, 12]; ps_list = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
R["phase_grid_loops_at_greedy"] = {"n_values": ns_list, "p_values": ps_list,
    "grid": [[bool(boundary(n, p)) for p in ps_list] for n in ns_list],
    "critical_n_for_p": {str(p): (1 - p) / p for p in ps_list}}
E_FRAC = 0.2 / 0.7  # 논문 탐험 변형: 비 reset 질량 0.7 중 오답 자식에 0.2
phase = {}
for n in (3, 5, 10):
    for p in (0.1, 0.2, 0.3, 0.4):
        stud = (p, (1 - p) / n, (1 - p) / n)
        row = {"greedy_loops": bool(boundary(n, p))}
        Ps, idx = build(n_arms=n, arm_len=4, reset=p, root_probs=stud)
        Ls, _ = length_acc(Ps, idx)
        row["student_len_tau1"] = Ls
        for name, e in (("noexp", 0.0), ("exp", E_FRAC)):
            tp = (p, (1 - p) * (1 - e), (1 - p) * e / (n - 1))
            Pt, it = build(n_arms=n, arm_len=4, reset=p, root_probs=tp)
            Lt, _ = length_acc(Pt, it)
            row[f"teacher_len_{name}"] = Lt; row[f"ratio_tau1_{name}"] = Ls / Lt
        # 탐욕(T=0): 루프 위상이면 예산 소진
        Q0 = temper_g(Ps, idx, 0); L0, A0 = length_acc(Q0, idx, BUD)
        row["greedy_len133"] = L0; row["greedy_acc133"] = A0
        phase[f"n{n}_p{p}"] = row
R["phase_G_n_4_tau1_greedy"] = phase
json.dump(R, open(HERE / "r1_margin_phase_results.json", "w"), ensure_ascii=False, indent=1, default=float)

print("sanity m0 tau1:", {k: round(v, 3) for k, v in sanity["m0_tau1_perfect"].items()})
print("chain32 m0:", R["chain32_m0"])
for m, v in R["teacher_by_margin"].items(): print("teacher m", m, {k: round(x, 3) for k, x in v.items()})
for t, v in R["perfect_student_m0.1_by_tau"].items(): print("perfect m0.1 tau", t, v)
for t, v in R["perfect_student_m0_by_tau"].items(): print("perfect m0 tau", t, v)
print(R["negative_margin_greedy"]); print(R["toy_persistence_budget_check"])
for k, v in phase.items(): print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
