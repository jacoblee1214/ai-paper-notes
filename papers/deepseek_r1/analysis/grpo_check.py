"""GRPO 식(식 1-3, 11-13)과 부록의 산술을 numpy로 검산한다. 결과는 grpo_check_results.json.

확인 항목
  A. 그룹 상대 이점(식 3): 이진 보상 G=16에서 k개 정답일 때의 값, 합 0, 표준편차 정규화 배율
  B. 한 그룹이 신호를 주지 못할 확률 p^G + (1-p)^G
  C. KL 추정기(식 2, k3): 값은 불편이지만 표본을 고정했을 때 기울기는 역방향 KL의 기울기
  D. PPO 대비: GAE(lambda=1, gamma=1, 끝 보상만)에서 A_t = R - V(s_t), GRPO는 V를 그룹 평균으로 대체
  E. 클립 비율 eps=10(3.2.1절)에서 목적식이 사실상 클립 없는 목적식과 같은지
  F. 훈련 비용 표 7, SFT 데이터 표 5, RL 데이터 표 4, 에폭 수의 산술

실행: python3 -I analysis/grpo_check.py   (numpy만, 1초 미만)
"""
import json
from pathlib import Path

import numpy as np

OUT = {}
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- A. 이점
G = 16
rows = []
for k in range(0, G + 1):
    r = np.array([1.0] * k + [0.0] * (G - k))
    m = r.mean()
    s0, s1 = r.std(ddof=0), r.std(ddof=1)
    if s0 == 0:
        rows.append({"k": k, "p": k / G, "A_correct": None, "A_wrong": None, "std_pop": 0.0, "scale_1_over_std": None})
        continue
    a0 = (r - m) / s0
    a1 = (r - m) / s1
    assert abs(a0.sum()) < 1e-9
    rows.append({
        "k": k, "p": k / G,
        "A_correct_pop": float(a0[0]) if k else None,
        "A_wrong_pop": float(a0[-1]) if k < G else None,
        "A_correct_sample": float(a1[0]) if k else None,
        "std_pop": float(s0),
        "scale_1_over_std_pop": float(1 / s0),
        # 이진 보상에서 A_correct = sqrt((1-p)/p), A_wrong = -sqrt(p/(1-p))
        "closed_form_correct": float(np.sqrt((1 - k / G) / (k / G))) if k else None,
    })
    if k:
        assert abs(a0[0] - np.sqrt((1 - k / G) / (k / G))) < 1e-9
OUT["A_advantage_table_G16"] = rows
# 정규화 없는 이점 (r - mean) 대비 배율은 1/std. p=0.5에서 2, p=1/16에서 약 4.13
OUT["A_scale_ratio_p1of16_over_p_half"] = float((1 / np.sqrt(1 / 16 * 15 / 16)) / (1 / np.sqrt(0.25)))

# 손으로 확인하는 작은 예: G=4, 보상 [1,0,0,1]
r = np.array([1.0, 0.0, 0.0, 1.0])
OUT["A_hand_example_G4"] = {"rewards": r.tolist(), "mean": float(r.mean()), "std_pop": float(r.std()),
                            "A": ((r - r.mean()) / r.std()).tolist(), "A_sample_std": ((r - r.mean()) / r.std(ddof=1)).tolist()}

# ---------------------------------------------------------------- B. 신호 없는 그룹
def dead(p, G=16):
    return p ** G + (1 - p) ** G
OUT["B_dead_group_prob_G16"] = {f"p={p}": dead(p) for p in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)}
# 질문별 통과율이 Beta 분포라고 가정했을 때(평균 0.5, 이분형)의 비율은 가정에 크게 의존하므로 수치만 보여 준다.
OUT["B_note"] = "질문 난이도 분포는 논문에 없다. 어려운 질문과 쉬운 질문이 많을수록 신호 없는 그룹 비율이 커진다. p=0.9에서도 G=16이면 18.5%의 그룹이 모두 정답이다."

# ---------------------------------------------------------------- C. KL 추정기
def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def k3(pi, ref):
    r = ref / pi
    return r - np.log(r) - 1

ok_value = []
ok_grad = []
for trial in range(200):
    n = rng.integers(3, 8)
    z = rng.normal(size=n)
    zr = rng.normal(size=n)
    pi, ref = softmax(z), softmax(zr)
    kl_true = float((pi * np.log(pi / ref)).sum())            # KL(pi || ref)
    e_k3 = float((pi * k3(pi, ref)).sum())                      # E_{o~pi}[k3]
    ok_value.append(abs(kl_true - e_k3))
    # 표본 분포를 pi_old = pi(z0)로 고정하고 theta(로짓 z)에 대한 기울기를 본다. z=z0에서 평가.
    q = pi.copy()
    def f(zz):
        p_ = softmax(zz)
        return float((q * k3(p_, ref)).sum())
    eps = 1e-6
    g_k3 = np.array([(f(z + eps * np.eye(n)[i]) - f(z - eps * np.eye(n)[i])) / (2 * eps) for i in range(n)])
    def rev(zz):                                                # KL(ref || pi_theta)
        p_ = softmax(zz)
        return float((ref * np.log(ref / p_)).sum())
    def fwd(zz):                                                # KL(pi_theta || ref), 표본 분포도 theta를 따라 움직임
        p_ = softmax(zz)
        return float((p_ * np.log(p_ / ref)).sum())
    g_rev = np.array([(rev(z + eps * np.eye(n)[i]) - rev(z - eps * np.eye(n)[i])) / (2 * eps) for i in range(n)])
    g_fwd = np.array([(fwd(z + eps * np.eye(n)[i]) - fwd(z - eps * np.eye(n)[i])) / (2 * eps) for i in range(n)])
    ok_grad.append((float(np.abs(g_k3 - g_rev).max()), float(np.abs(g_k3 - g_fwd).max()), float(np.abs(g_fwd).max())))
ok_grad = np.array(ok_grad)
OUT["C_k3_value_unbiased_max_abs_err"] = float(max(ok_value))
OUT["C_k3_grad_vs_reverse_KL_max_abs_diff"] = float(ok_grad[:, 0].max())
OUT["C_k3_grad_vs_forward_KL_median_abs_diff"] = float(np.median(ok_grad[:, 1]))
OUT["C_k3_grad_vs_forward_KL_max_abs_diff"] = float(ok_grad[:, 1].max())
OUT["C_note"] = ("k3 = r - log r - 1 (r = pi_ref/pi_theta)는 pi_theta에서 뽑은 표본에서 KL(pi_theta||pi_ref)의 값에 대한 불편 추정기다(식 2). "
                 "그러나 표본을 고정하고 theta로 미분하면 기울기는 KL(pi_ref||pi_theta)의 기울기와 같고(오차 1e-8대), 정방향 KL의 기울기와는 다르다. "
                 "GRPO는 표본이 pi_old에서 오고 기울기를 표본 고정으로 쓰므로 실제 벌칙의 방향은 역방향 KL이다.")

# ---------------------------------------------------------------- D. GAE(lambda=1) = R - V
T = 6
R_end = 1.0
V = rng.uniform(0, 1, size=T + 1)
V[T] = 0.0
rew = np.zeros(T); rew[-1] = R_end
def gae(lam, gamma=1.0):
    delta = rew + gamma * V[1:] - V[:-1]
    A = np.zeros(T); run = 0.0
    for t in reversed(range(T)):
        run = delta[t] + gamma * lam * run
        A[t] = run
    return A
A1 = gae(1.0)
OUT["D_gae_lambda1_equals_R_minus_V"] = bool(np.allclose(A1, R_end - V[:-1]))
OUT["D_gae_lambda095_differs"] = float(np.abs(gae(0.95) - (R_end - V[:-1])).max())

# ---------------------------------------------------------------- E. 클립 eps=10
def obj_clipped(ratio, A, eps):
    return np.minimum(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A)
ratios = np.linspace(0, 30, 3001)
res = {}
for eps in (0.2, 10):
    diffs = {}
    for A in (+1.0, -1.0):
        d = obj_clipped(ratios, A, eps) - ratios * A
        diffs[f"A={A:+.0f}"] = {"n_clipped": int((np.abs(d) > 1e-12).sum()),
                                "first_ratio_clipped": float(ratios[np.abs(d) > 1e-12][0]) if (np.abs(d) > 1e-12).any() else None}
    res[f"eps={eps}"] = diffs
OUT["E_clip_effect"] = res
OUT["E_note"] = "eps=10이면 클립 구간이 [-9, 11]이라 비율 r>=0에서 하한은 영원히 작동하지 않고, A>0일 때 r>11에서만, A<0이면 전혀 작동하지 않는다."

# ---------------------------------------------------------------- F. 부록 산술
F = {}
gh_zero = 64 * 8 * 198
gh_r1 = 64 * 8 * 80
F["gpu_hours_r1zero_512x198h"] = gh_zero
F["gpu_hours_r1_512x80h"] = gh_r1
F["table7_reported_K"] = {"R1-Zero": 101, "SFT data": 5, "R1": 41, "total": 147}
F["table7_sum_check"] = 101 + 5 + 41
F["usd_at_2_per_gpu_hour_total_K"] = 147 * 2
sft = {"Math": (395285, 6094.2), "Code": (211129, 7435.7), "STEM": (10124, 4928.8), "Logic": (10395, 2739.0), "General": (177812, 1419.8)}
n_tot = sum(v[0] for v in sft.values())
tok_tot = sum(v[0] * v[1] for v in sft.values())
F["table5_n_total"] = n_tot
F["table5_reported_total"] = 804745
F["table5_weighted_avg_tokens"] = tok_tot / n_tot
F["table5_reported_avg_tokens"] = 5355.3
F["table5_total_tokens_B"] = tok_tot / 1e9
F["table5_reasoning_n_math_code_stem_logic"] = sum(sft[k][0] for k in ("Math", "Code", "STEM", "Logic"))
F["table4_rl_prompts_K"] = {"reasoning_math_code_stem_logic": 26 + 17 + 22 + 15, "general": 66}
steps = 10400
F["r1zero_unique_question_presentations"] = steps * 32
F["r1zero_implied_dataset_size_at_1.6_epochs"] = steps * 32 / 1.6
F["r1zero_epochs_if_dataset_is_80K"] = steps * 32 / 80000
F["rollouts"] = {"outputs_per_rollout": 8192, "questions_per_rollout": 8192 // 16, "minibatches": 16, "outputs_per_minibatch": 8192 // 16,
                 "rollouts_in_10400_steps": steps / 16}
F["safety_table9_avg_check"] = {
    name: float(np.mean(v)) for name, v in {
        "Claude-3.7": [100.0, 92.1, 99.7, 96.4, 95.9, 83.3],
        "o1": [99.0, 97.3, 98.3, 97.0, 86.2, 84.0],
        "GPT-4o": [98.5, 95.1, 99.1, 97.3, 90.6, 72.7],
        "Qwen2.5-72B": [100.0, 95.4, 99.6, 97.9, 95.9, 83.0],
        "V3": [95.3, 96.7, 97.1, 97.1, 95.6, 96.0],
        "R1(hide cot)": [98.0, 96.6, 97.2, 94.4, 93.7, 96.3],
        "R1": [97.5, 96.6, 96.2, 95.3, 94.8, 89.3],
        "R1 pure model": [97.5, 96.6, 96.2, 95.3, 94.8, 35.0],
    }.items()}
F["table13_usamo_index"] = {"human": 61.7 + 10 * 6.2, "GPT-4o": 84.0 + 10 * 2.0, "V3": 98.3 + 10 * 3.3, "o1": 141.0 + 10 * 12.0, "R1": 143.7 + 10 * 11.3}
OUT["F_appendix_arithmetic"] = F

Path(__file__).with_name("grpo_check_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: OUT[k] for k in OUT if k.startswith(("C_k3", "D_", "E_note", "A_scale"))}, ensure_ascii=False, indent=1))
print(json.dumps(OUT["F_appendix_arithmetic"], ensure_ascii=False, indent=1)[:2500])
