"""R3: 질문 사이 파라미터를 공유하는 표 정책에서 기대 GRPO 10스텝이 Pass@K를 낮추는 조건을 닫힌 식과 정확한 합으로 찾는다.

모형(03 §7.2의 답 클래스 소프트맥스 표를 확장): 질문 q마다 답 클래스 C = 4개, 정답 클래스 a_q(질문마다 다를 수 있음), 로짓 z[q, :].
공유 파라미터: 로짓이 질문 임베딩 x_q 위의 선형 함수이고 x_q = (sqrt(1 - rho) e_q, sqrt(rho) u)(u는 모든 질문이 공유하는 단위 벡터)이면
한 스텝의 로짓 변화가 dz_q = lr * [(1 - rho) g_q + rho * mean_q' g_q'] 가 된다(g_q는 질문 q의 기대 GRPO 기울기 c(p_q, G) p_q (e_{a_q} - pi_q)).
rho = 0은 03 §7.2와 같은 질문별 독립 표, rho = 1은 모든 질문이 같은 로짓 변화를 받는 완전 공유.
학습 없음: 기대 기울기(닫힌 식 c(p, G))의 10스텝, Pass@K = 1 - (1 - p)^K의 정확한 값. 결과: r3_shared_params_passk_results.json
실행: python r3_shared_params_passk.py (torch, minimal_impl과 같은 폴더)
"""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import minimal_impl as m

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).parent
C = 4
Q = 20                                   # 질문 20개(비율을 5% 단위로 나누기 위해)
STEPS = 10
KS = (1, 4, 8, 16, 32, 64)


def make_population(f_minority, pA=0.6, pB=0.05, q0B=0.7):
    """다수형 A: 정답 클래스 0, pi = [pA, 나머지 균등 3개]. 소수형 B: 정답 클래스 1(pB), 클래스 0의 확률이 q0B (다수형의 정답 클래스가 B에서는 오답 모드)."""
    nB = round(f_minority * Q)
    a = torch.tensor([0] * (Q - nB) + [1] * nB)
    piA = torch.tensor([pA] + [(1 - pA) / 3] * 3)
    rest = (1 - q0B - pB) / 2
    piB = torch.tensor([q0B, pB, rest, rest])
    pi = torch.stack([piA] * (Q - nB) + [piB] * nB)
    return torch.log(pi), a


def p_correct(z, a):
    return F.softmax(z, -1)[torch.arange(z.shape[0]), a]


def grad_z(z, a, G):
    """질문별 기대 GRPO 기울기: c(p, G) p (e_a - pi) (길이 정규화 없음, KL 없음)."""
    pi = F.softmax(z, -1)
    p = pi[torch.arange(z.shape[0]), a]
    e = F.one_hot(a, C).to(pi.dtype)
    return (m.grpo_scale_factor(p, G) * p).unsqueeze(-1) * (e - pi)


def shared_step(z, a, G, lr, rho):
    g = grad_z(z, a, G)
    return z + lr * ((1 - rho) * g + rho * g.mean(0, keepdim=True))


def run(z0, a, G, lr, rho, steps=STEPS):
    z = z0.clone()
    for _ in range(steps):
        z = shared_step(z, a, G, lr, rho)
    return z


def passk(z, a, K):
    return m.pass_at_k(p_correct(z, a), K)


def calibrate_lr(z0, a, G, target_gain=0.05):
    """rho = 0에서 10스텝 뒤 평균 Pass@1 증분이 target_gain이 되는 학습률(스칼라 이분법). 다른 rho에는 같은 lr을 쓴다."""
    lo, hi = 0.0, 1e4
    base = float(passk(z0, a, 1).mean())
    for _ in range(200):
        mid = (lo + hi) / 2
        if float(passk(run(z0, a, G, mid, 0.0), a, 1).mean()) - base < target_gain:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def first_order(z0, a, G, K):
    """평균 Pass@K의 lr에 대한 도함수(lr = 0)를 (1 - rho) A + rho B로 쓸 때의 A, B. A는 자기 질문 항(>= 0), B는 다른 질문에서 오는 공유 항."""
    pi = F.softmax(z0, -1)
    p = pi[torch.arange(Q), a]
    e = F.one_hot(a, C).to(pi.dtype)
    gradp = p.unsqueeze(-1) * (e - pi)                     # grad_z p_q
    g = grad_z(z0, a, G)
    w = K * (1 - p) ** (K - 1)                             # d Pass@K / d p
    A = (w * (gradp * g).sum(-1)).mean()
    gbar = g.mean(0, keepdim=True)
    B = (w * (gradp * gbar).sum(-1)).mean()
    return float(A), float(B)


def main():
    out = {"setup": {"Q": Q, "C": C, "steps": STEPS, "pA": 0.6, "pB": 0.05, "q0B": 0.7}}
    # --- 대조군: 모든 질문의 정답 클래스가 같으면 어떤 rho에서도 Pass@K는 내려가지 않는다 ---
    z0, a = make_population(0.0)
    ctrl = {}
    for G in (8, 64):
        lr = calibrate_lr(z0, a, G)
        rows = {}
        for rho in (0.0, 0.5, 1.0):
            z = run(z0, a, G, lr, rho)
            rows[str(rho)] = {f"dPass@{K}": round(float(passk(z, a, K).mean() - passk(z0, a, K).mean()), 5) for K in KS}
            rows[str(rho)]["min_dp_over_prompts"] = float((p_correct(z, a) - p_correct(z0, a)).min())
        ctrl[f"G={G}"] = {"lr": lr, **rows}
    out["control_same_correct_class"] = ctrl

    # --- 주 실험: 소수형 비율 f, 공유도 rho, G = 64 ---
    main_tab = {}
    for G in (8, 64):
        for f in (0.1, 0.25, 0.5):
            z0, a = make_population(f)
            lr = calibrate_lr(z0, a, G)
            base = {K: float(passk(z0, a, K).mean()) for K in KS}
            rows = {}
            for rho in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
                z = run(z0, a, G, lr, rho)
                d = {f"dPass@{K}": round(100 * (float(passk(z, a, K).mean()) - base[K]), 2) for K in KS}   # %p
                mask = a == 1
                d["dp_B_prompts_(%p)"] = round(100 * float((p_correct(z, a) - p_correct(z0, a))[mask].mean()), 2) if bool(mask.any()) else None
                d["dp_A_prompts_(%p)"] = round(100 * float((p_correct(z, a) - p_correct(z0, a))[~mask].mean()), 2)
                rows[str(rho)] = d
            thr = {}
            for K in KS:
                A, B = first_order(z0, a, G, K)
                thr[str(K)] = {"A_own": A, "B_shared": B, "rho_star_first_order": (A / (A - B)) if B < 0 else None}
            main_tab[f"G={G}|f={f}"] = {"lr": lr, "base_pass_at_K(%)": {str(K): round(100 * base[K], 2) for K in KS}, "by_rho": rows, "first_order": thr}
    out["main"] = main_tab

    # --- 질문 분포: 소수형의 난이도 pB와 G = 64, rho = 0.5, f = 0.25 ---
    hard = {}
    for pB in (0.02, 0.05, 0.1, 0.2, 0.3):
        z0, a = make_population(0.25, pB=pB)
        lr = calibrate_lr(z0, a, 64)
        base = {K: float(passk(z0, a, K).mean()) for K in (1, 64)}
        row = {}
        for rho in (0.0, 0.5, 1.0):
            z = run(z0, a, 64, lr, rho)
            row[str(rho)] = {"dPass@1_(%p)": round(100 * (float(passk(z, a, 1).mean()) - base[1]), 2), "dPass@64_(%p)": round(100 * (float(passk(z, a, 64).mean()) - base[64]), 2),
                             "dp_B_(%p)": round(100 * float((p_correct(z, a) - p_correct(z0, a))[a == 1].mean()), 2)}
        hard[f"pB={pB}"] = row
    out["minority_difficulty_G64_f0.25"] = hard

    # --- 다수형의 정답률 pA 영향 (소수형 pB = 0.05, f = 0.25, G = 64, rho = 0.5) ---
    easy = {}
    for pA in (0.3, 0.6, 0.9):
        z0, a = make_population(0.25, pA=pA)
        lr = calibrate_lr(z0, a, 64)
        base = float(passk(z0, a, 64).mean())
        z = run(z0, a, 64, lr, 0.5)
        easy[f"pA={pA}"] = {"dPass@64_(%p)": round(100 * (float(passk(z, a, 64).mean()) - base), 2), "lr": lr}
    out["majority_accuracy_G64_f0.25_rho0.5"] = easy
    (HERE / "r3_shared_params_passk_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out["main"].items():
        print(k, "lr", round(v["lr"], 3))
        for rho, d in v["by_rho"].items():
            print("   rho", rho, {a_: b_ for a_, b_ in d.items() if a_ in ("dPass@1", "dPass@8", "dPass@64", "dp_B_prompts_(%p)", "dp_A_prompts_(%p)")})
        print("   rho*", {K: (round(t["rho_star_first_order"], 3) if t["rho_star_first_order"] is not None else None) for K, t in v["first_order"].items()})
    print(json.dumps(out["control_same_correct_class"]))
    print(json.dumps(out["minority_difficulty_G64_f0.25"]))
    print(json.dumps(out["majority_accuracy_G64_f0.25_rho0.5"]))


if __name__ == "__main__":
    main()
