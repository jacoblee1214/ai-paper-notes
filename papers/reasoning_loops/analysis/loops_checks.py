"""Wait, Wait, Wait... Why Do Reasoning Models Loop? (arXiv:2512.12895) 재계산.

논문 표 1·2와 그림 6·11에서 읽은 인쇄값, 그리고 합성 별 그래프 과제의 닫힌 식·정확한 마르코프 연쇄만 쓴다.
모델 추론, 학습, 난수 표집, API 호출 없음. 단일 스레드 numpy/scipy.
실행: OMP_NUM_THREADS=1 python3 analysis/loops_checks.py
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact, norm

OUT = Path(__file__).resolve().parent / "loops_checks_results.json"
R = {}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def fisher(p1, p2, n):
    """비율 두 개(소수 2자리)를 n개 중 개수로 되돌려 비짝 Fisher 정확 검정."""
    k1, k2 = round(p1 * n), round(p2 * n)
    return fisher_exact([[k1, n - k1], [k2, n - k2]])[1]


def ztest(p1, p2, n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return 2 * (1 - norm.cdf(abs(p1 - p2) / se)), se


# ---------------------------------------------------------------- 1. 표 1 (n,k) 정의별 T=0 반복 비율
T1_COLS = ["(20,20)", "(30,20)", "(30,30)", "(30,60)", "(40,20)"]
T1 = {
    "R1-Distill-Qwen-1.5B": [0.76, 0.76, 0.75, 0.72, 0.75],
    "R1-Distill-Qwen-7B": [0.51, 0.49, 0.48, 0.41, 0.49],
    "R1-Distill-Qwen-32B": [0.40, 0.37, 0.33, 0.22, 0.36],
    "OpenThinker3-1.5B": [0.33, 0.30, 0.28, 0.27, 0.29],
    "OpenThinker3-7B": [0.12, 0.10, 0.09, 0.09, 0.09],
    "QwQ-32B": [0.04, 0.04, 0.03, 0.03, 0.03],
    "R1-Distill-Llama-8B": [0.56, 0.54, 0.51, 0.41, 0.53],
    "Phi-4-reasoning": [0.46, 0.43, 0.42, 0.41, 0.42],
    "Phi-4-reasoning-plus": [0.49, 0.45, 0.44, 0.42, 0.44],
}
T2_COLS = ["(10,10)", "(10,20)", "(10,40)", "(30,20)"]
T2 = {
    "R1-Distill-Qwen-1.5B": [0.89, 0.80, 0.77, 0.76],
    "R1-Distill-Qwen-7B": [0.74, 0.58, 0.52, 0.49],
    "R1-Distill-Qwen-32B": [0.64, 0.47, 0.41, 0.37],
    "OpenThinker3-1.5B": [0.84, 0.59, 0.38, 0.30],
    "OpenThinker3-7B": [0.72, 0.37, 0.16, 0.10],
    "QwQ-32B": [0.49, 0.16, 0.06, 0.04],
}
N_PROB, N_SAMP = 60, 1200  # AIME 2024 I·II + 2025 I·II = 60문항, 문항당 20표본

# 1a. 인쇄값이 "60문항 중 정수 개"로 설명되는지(T=0 표본이 문항 안에서 모두 같은지) 점검
grid = {}
bad = []
for m, row in T1.items():
    for c, v in zip(T1_COLS, row):
        ok = any(round(k / N_PROB, 2) == v for k in range(N_PROB + 1))
        grid[f"{m}|{c}"] = ok
        if not ok:
            bad.append(f"{m} {c} {v}")
R["t1_grid_feasible_60"] = {"n_cells": len(grid), "n_feasible": sum(grid.values()), "infeasible_examples": bad[:12]}

# 1b. (30,20) 열의 Wilson 구간: n=60(문항 단위, 보수) 와 n=1200(표본 독립 가정, 낙관)
base = {}
for m, row in T1.items():
    p = row[1]
    base[m] = {"p": p, "wilson_n60": wilson(p, 60), "wilson_n1200": wilson(p, 1200)}
R["t1_30_20_ci"] = base

# 1c. 핵심 대조들 (T=0, (30,20))
def contrast(a, b, col=1, table=T1):
    pa, pb = table[a][col], table[b][col]
    p60 = fisher(pa, pb, 60)
    p1200, se = ztest(pa, pb, 1200)
    d = pa - pb
    se60 = math.sqrt(pa * (1 - pa) / 60 + pb * (1 - pb) / 60)
    return {"a": a, "b": b, "pa": pa, "pb": pb, "diff": round(d, 3), "fisher_p_n60": round(p60, 4),
            "z_p_n1200": float(f"{p1200:.3g}"), "diff_ci95_n60": [round(d - 1.96 * se60, 3), round(d + 1.96 * se60, 3)],
            "diff_ci95_n1200": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)]}

R["contrasts"] = {
    "student1.5B_vs_teacher": contrast("OpenThinker3-1.5B", "QwQ-32B"),
    "student7B_vs_teacher": contrast("OpenThinker3-7B", "QwQ-32B"),
    "qwen1.5B_vs_7B": contrast("R1-Distill-Qwen-1.5B", "R1-Distill-Qwen-7B"),
    "qwen7B_vs_32B": contrast("R1-Distill-Qwen-7B", "R1-Distill-Qwen-32B"),
    "qwen1.5B_vs_32B": contrast("R1-Distill-Qwen-1.5B", "R1-Distill-Qwen-32B"),
    "ot1.5B_vs_7B": contrast("OpenThinker3-1.5B", "OpenThinker3-7B"),
    "phi_reasoning_vs_plus": contrast("Phi-4-reasoning", "Phi-4-reasoning-plus"),
}
# 동등성(TOST, 마진 ±0.10) 가능 여부: 90% 신뢰구간 반폭
for key, n in (("n60", 60), ("n1200", 1200)):
    pa, pb = 0.43, 0.45
    se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    R["contrasts"]["phi_reasoning_vs_plus"][f"ci90_halfwidth_{key}"] = round(1.645 * se, 3)

# 1d. 정의 민감도: 학생 1.5B 대 교사의 격차가 (n,k)에 따라 어떻게 변하나
sens = {}
for i, c in enumerate(T2_COLS):
    s, t = T2["OpenThinker3-1.5B"][i], T2["QwQ-32B"][i]
    s7 = T2["OpenThinker3-7B"][i]
    sens[c] = {"student1.5B": s, "student7B": s7, "teacher": t, "ratio_1.5B": round(s / t, 2),
               "diff_1.5B": round(s - t, 2), "fisher_p_n60_1.5B": float(f"{fisher(s, t, 60):.3g}"),
               "fisher_p_n60_7B": round(fisher(s7, t, 60), 4)}
R["definition_sensitivity_student_teacher"] = sens

# ---------------------------------------------------------------- 2. 쉬운·어려운 문항 (그림 11), 문항 20개씩
F11 = {  # (어려운 5×4, 쉬운 5×4) 그림 11에서 읽은 값
    "R1-Distill-Qwen-1.5B": (0.97, 0.33), "R1-Distill-Qwen-7B": (0.89, 0.03), "R1-Distill-Qwen-32B": (0.73, 0.01),
    "OpenThinker3-1.5B": (0.51, 0.13), "OpenThinker3-7B": (0.28, 0.03), "QwQ-32B": (0.07, 0.01),
    "R1-Distill-Llama-8B": (0.79, 0.12), "Phi-4-reasoning": (0.29, 0.62), "Phi-4-reasoning-plus": (0.13, 0.63),
}
f11 = {}
for m, (h, e) in F11.items():
    f11[m] = {"hard": h, "easy": e, "fisher_p_n20": float(f"{fisher(h, e, 20):.3g}"), "wilson_hard_n20": wilson(h, 20), "wilson_easy_n20": wilson(e, 20)}
R["hard_easy_fig11"] = f11
# Holm 보정(9개 모형)
_ps = sorted((v["fisher_p_n20"], m) for m, v in f11.items())
_holm, _run = {}, 0.0
for i, (p, m) in enumerate(_ps):
    _run = max(_run, min(1.0, p * (len(_ps) - i)))
    _holm[m] = round(_run, 4)
for m in f11:
    f11[m]["holm_p"] = _holm[m]
# 두 구간 평균이 전체 평균(그림 6)과 맞는지: 중간 30문항의 반복 비율 = (60*전체 - 20*hard - 20*easy)/20
mid = {}
for m, (h, e) in F11.items():
    overall = T1[m][1]
    mid[m] = round((60 * overall - 20 * h - 20 * e) / 20, 3)
R["implied_middle20_loop_rate"] = mid

# ---------------------------------------------------------------- 3. 명제 3.1 검산
def mle_check(p, n):
    """context 무시 학습기의 최대우도 해: 행동 빈도. n개 hard 문맥이 같은 확률로 나옴."""
    # 행동 a0: p, a_i: (1-p)/n -> 경험 분포가 곧 최대우도 (교차 엔트로피 최소)
    q0, qi = p, (1 - p) / n
    # 수치 확인: q0 주변을 훑어 로그우도가 최대인 q0
    grid = np.linspace(1e-4, 1 - 1e-4, 200001)
    ll = p * np.log(grid) + (1 - p) * np.log((1 - grid) / n)
    return q0, qi, float(grid[ll.argmax()])


prop = {}
for p, n in ((0.3, 5), (0.3, 2), (0.3, 3), (0.1, 5)):
    q0, qi, q0_num = mle_check(p, n)
    prop[f"p={p},n={n}"] = {"closed_q0": q0, "numeric_q0": round(q0_num, 4), "hard_each": round(qi, 4),
                            "greedy_picks_easy": q0 > qi, "threshold_n_greater_than": round((1 - p) / p, 3)}
R["prop31"] = prop

# 탐험 변형: 뿌리의 교사 분포 = reset 0.3, 정답 0.5, 오답 4개 x 0.05. 정답/오답 구분 못하면 5개에 0.7/5
R["prop31"]["root_exploration"] = {"student_each_arm": 0.7 / 5, "reset": 0.3, "greedy_picks_reset": 0.3 > 0.7 / 5,
                                   "teacher_greedy_correct": 0.5 > 0.3}

# ---------------------------------------------------------------- 4. 별 그래프 마르코프 연쇄 (정확 계산)
def build(n_arms=5, arm_len=4, reset=0.3, root_probs=None):
    """상태: S, R, 정답 팔 a1..a_L(a_L=goal 흡수), 오답 팔 j: w_j1..w_jL (리프는 S로).
    root_probs = (reset, correct, wrong_each) 뿌리 분포. None이면 일반 규칙.
    반환: 전이행렬 P (흡수 상태는 자기 루프), 인덱스 사전, goal 인덱스."""
    idx = {"S": 0, "R": 1}
    for i in range(1, arm_len + 1):
        idx[f"a{i}"] = len(idx)
    for j in range(n_arms - 1):
        for i in range(1, arm_len + 1):
            idx[f"w{j}_{i}"] = len(idx)
    N = len(idx)
    P = np.zeros((N, N))
    P[idx["S"], idx["S"]] = reset
    P[idx["S"], idx["R"]] = 1 - reset
    rp = root_probs
    P[idx["R"], idx["S"]] = rp[0]
    P[idx["R"], idx["a1"]] = rp[1]
    for j in range(n_arms - 1):
        P[idx["R"], idx[f"w{j}_1"]] = rp[2]
    for i in range(1, arm_len):
        P[idx[f"a{i}"], idx["S"]] += reset
        P[idx[f"a{i}"], idx[f"a{i+1}"]] += 1 - reset
    P[idx[f"a{arm_len}"], idx[f"a{arm_len}"]] = 1.0  # goal 흡수
    for j in range(n_arms - 1):
        for i in range(1, arm_len):
            P[idx[f"w{j}_{i}"], idx["S"]] += reset
            P[idx[f"w{j}_{i}"], idx[f"w{j}_{i+1}"]] += 1 - reset
        P[idx[f"w{j}_{arm_len}"], idx["S"]] = 1.0
    assert np.allclose(P.sum(1), 1)
    return P, idx


def length_acc(P, idx, budget=None, tol=1e-13, max_steps=200000):
    """S에서 시작. 응답 길이 = 방문한 상태 수(시작 S 포함, goal 포함). 정확도 = 예산 안에 goal.
    budget=None이면 무제한(기댓값은 기본 행렬로 계산)."""
    goal = idx[[k for k in idx if k.startswith("a")][-1]]
    N = P.shape[0]
    if budget is None:
        Q = P.copy()
        trans = [i for i in range(N) if i != goal]
        Qt = Q[np.ix_(trans, trans)]
        Nfund = np.linalg.inv(np.eye(len(trans)) - Qt)
        steps = Nfund.sum(1)[trans.index(0)]  # S에서 goal까지 기대 전이 수
        return steps + 1.0, 1.0
    v = np.zeros(N); v[0] = 1.0   # 토큰 1 = S
    length = 1.0
    for t in range(2, budget + 1):
        length += 1.0 - v[goal]    # 직전 토큰이 goal이 아니면 토큰 t가 생성됨
        v = v @ P                  # v = 토큰 t의 상태 분포
    return length, float(v[goal])


def temper(P, idx, tau):
    """상태별 전이 확률에 온도 tau를 적용: p_i^(1/tau) 재정규화. tau=0은 argmax(동률은 균등)."""
    Q = P.copy()
    for s in range(P.shape[0]):
        row = P[s]
        nz = row > 0
        if row[s] == 1.0:
            continue
        if tau == 0:
            m = row.max()
            w = np.where(np.isclose(row, m), 1.0, 0.0)
        else:
            w = np.where(nz, row ** (1 / tau), 0.0)
        Q[s] = w / w.sum()
    return Q


def root_reset_rate(Q, idx):
    return Q[idx["R"], idx["S"]]

# 4a. 교사(완벽 학습기) 기댓값 길이
BUD = 133  # 응답 예산 추정: 총 200토큰 - 프롬프트 약 67토큰(간선 21개x2 + 구분자 + 시작·목표·'=')
teach_exp, idx = None, None
P_t, idx = build(root_probs=(0.3, 0.5, 0.05))
L_unl, _ = length_acc(P_t, idx)
L_bud, A_bud = length_acc(P_t, idx, BUD)
R["teacher_G55_exp"] = {"expected_len_unbounded": round(L_unl, 3), "len_budget133": round(L_bud, 3), "acc_budget133": round(A_bud, 4),
                        "paper_len": 24.6}
P_t0, idx0 = build(root_probs=(0.3, 0.7, 0.0))
L0, _ = length_acc(P_t0, idx0)
R["teacher_G55_noexp_unbounded_len"] = round(L0, 3)
# 4 절의 순수 무작위 보행(리셋 없음, 뿌리에서 5개 균등, 복원): 닫힌 식 = 2 + 4 + (n-1)*6 = 30
R["pure_random_walk_G55_expected_len"] = 6 + 4 * 6  # S,R,팔4 + 실패 4회 x (팔4+S+R)
R["pure_random_walk_paper"] = {"teacher": 29.92, "learned": 29.56, "closed_form": 30}

# 4b. 마르코프 학생: 뿌리에서 5개 팔에 0.7/5씩, reset 0.3 (명제 3.1의 극단)
P_s, idx = build(root_probs=(0.3, 0.14, 0.14))
res = {}
for tau in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
    Q = temper(P_s, idx, tau)
    if tau == 0:
        res[str(tau)] = {"root_reset_prob": float(Q[idx["R"], idx["S"]]), "note": "S->R->S 무한 반복, 예산까지 소진"}
        L, A = length_acc(Q, idx, BUD)
    else:
        L, A = length_acc(Q, idx, BUD)
        res[str(tau)] = {"root_reset_prob": round(float(Q[idx["R"], idx["S"]]), 4)}
    res[str(tau)].update({"len_budget133": round(L, 2), "acc_budget133": round(A, 4)})
Lu, _ = length_acc(P_s, idx)
res["tau1_unbounded_len"] = round(Lu, 2)
res["paper_tau1"] = {"len": 67.4, "acc": 0.7225, "teacher_len": 24.6, "ratio": round(67.4 / 24.6, 3)}
R["markov_student_G55_exp"] = res

# 예산 민감도 (tau=1)
sens_b = {}
for B in (110, 133, 150, 198):
    L, A = length_acc(P_s, idx, B)
    sens_b[str(B)] = {"len": round(L, 2), "acc": round(A, 4)}
R["markov_student_tau1_budget_sensitivity"] = sens_b

# 4c. 4절: 연속 argmax 일치와 탐욕 정확도의 정합성(장난감).
# argmax가 직전과 같을 확률 rho=0.8046(논문), 바뀌면 나머지 4개 중 균등. 정답이 top이 되면 성공.
rho = 0.8046
V = int((BUD - 2) / 6)  # 실패 한 번당 6토큰(팔4+S+R)이므로 뿌리 방문 가능 횟수
def toy_greedy_acc(rho, V, n=5):
    # 상태: 현재 top이 정답인지. 첫 방문에서 정답이면 성공.
    p_succ = 1 / n
    p_wrong = 1 - p_succ
    for _ in range(V - 1):
        # 오답 top: 바뀌면 다른 n-1개 중 정답 확률 1/(n-1), 안 바뀌면 오답 유지
        p_succ += p_wrong * (1 - rho) * (1 / (n - 1))
        p_wrong = p_wrong * (rho + (1 - rho) * (n - 2) / (n - 1))
    return p_succ
R["toy_greedy_accuracy_from_persistence"] = {"rho": rho, "root_visits_V": V, "toy_acc": round(toy_greedy_acc(rho, V), 4),
                                             "paper_acc_T0": 0.4443, "persistent_limit_rho1": 0.2}

# 4d. 탐욕 정확도 0.4443을 내려면 오답 top의 지속 확률이 얼마여야 하나
from scipy.optimize import brentq
rho_need = brentq(lambda r: toy_greedy_acc(r, V) - 0.4443, 0.5, 0.9999)
R["toy_greedy_accuracy_from_persistence"]["rho_needed_for_0.4443"] = round(rho_need, 4)

# 4e. 부록 B.1: 한 접두사에서 50개 연속 생성, GPT-5가 핵심 통찰 포함 여부 판정
b1 = {}
for T, (ks, kt) in {"0.7": (1, 34), "1.0": (8, 32), "B2_0.7": (19, 50), "B2_1.0": (21, 48)}.items():
    b1[T] = {"student": f"{ks}/50", "teacher": f"{kt}/50", "fisher_p": float(f"{fisher_exact([[ks, 50-ks],[kt, 50-kt]])[1]:.3g}"),
             "wilson_student": wilson(ks / 50, 50), "wilson_teacher": wilson(kt / 50, 50)}
R["appendix_B1_prefix"] = b1

# 4f. 부록 A.4 GPQA Diamond(198문항 x 4응답, 온도 0), 그림 12에서 읽은 값. n=198은 문항 단위(보수)
G = {"R1-Distill-Qwen-1.5B": 0.78, "R1-Distill-Qwen-7B": 0.42, "R1-Distill-Qwen-32B": 0.27,
     "OpenThinker3-1.5B": 0.75, "OpenThinker3-7B": 0.27, "QwQ-32B": 0.07}
gp = {"values": G, "wilson_n198": {m: wilson(v, 198) for m, v in G.items()}}
for a, b in (("OpenThinker3-1.5B", "QwQ-32B"), ("OpenThinker3-7B", "QwQ-32B"), ("R1-Distill-Qwen-7B", "R1-Distill-Qwen-32B"),
             ("R1-Distill-Qwen-1.5B", "R1-Distill-Qwen-7B"), ("OpenThinker3-1.5B", "OpenThinker3-7B")):
    gp[f"{a}_vs_{b}"] = {"diff": round(G[a] - G[b], 2), "fisher_p_n198": float(f"{fisher(G[a], G[b], 198):.3g}")}
R["gpqa_fig12"] = gp

# 5. 인용 가능한 산술 (논문 서술 확인)
R["arith"] = {"ratio_67.4_over_24.6": round(67.4 / 24.6, 3), "paper_blowup": 2.74,
              "student_len_gap_1.5B_vs_teacher_T1_fig1": "약 19000 대 14800 (그림 1 오른쪽에서 읽은 값)"}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps(R, ensure_ascii=False, indent=1))
