"""식 (5)와 완화책의 1차 항등식 검산: 고정된 작은 표 정책에서 정확한 기댓값으로 확인한다.

난수와 표본추출은 없다. 정책은 프롬프트 하나, CoT 3개, 출력 3개의 소프트맥스 표이고
로짓은 고정 행렬 A, B_c와 매개변수 theta의 곱이다. E[M]은 합으로 정확히 계산한다.
확인할 것:
 (i)   nabla = nabla_out + nabla_CoT (부록 A.1, 식 9-14)
 (ii)  한 걸음 뒤 E[M_CoT] 차이 = -eta*lambda*(nabla_CoT E[Mout] + nabla_out E[Mout]) . nabla_CoT E[M_CoT] (식 5), eta->0에서 비 -> 1
 (iii) 보상 표적화(식 8에서 nabla_CoT E[Mout] 제거)면 차이의 1차 항이 -eta*lambda*nabla_out E[Mout] . nabla_CoT E[M_CoT]뿐
 (iv)  Mind & Face(매개변수 분리)면 nabla_out E[Mout] . nabla_CoT E[M_CoT] = 0 정확히
 (v)   두 내적의 부호는 보장되지 않는다(부호가 반대인 고정 M_CoT가 있다)
실행: python3 -I analysis/verify_eq5.py  -> analysis/verify_eq5_results.json
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NC, NO, K = 3, 3, 7  # CoT 수, 출력 수, 매개변수 수 (공유 매개변수 모형)

def fixed(shape, phase):
    n = int(np.prod(shape))
    return np.sin(phase + 1.7 * np.arange(n)).reshape(shape)

A = fixed((NC, K), 0.3)             # CoT 로짓 = A theta
B = fixed((NC, NO, K), 1.1)         # c번째 CoT의 출력 로짓 = B[c] theta
R_TASK = np.array([[1.0, 0.0, 0.2], [0.9, 0.1, 0.0], [0.0, 1.0, 0.3]])
M_OUT = np.array([0.9, 0.5, 0.1])    # 출력 감시기: 출력 o에만 의존
M_COT = np.array([0.8, 0.3, 0.6])    # CoT 감시기: CoT c에만 의존
LAM = 2.0

def sm(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

def probs(th):
    pc = sm(A @ th)                                   # (NC,)
    po = sm(B @ th)                                   # (NC, NO)  po[c,o]
    return pc, po

def jac_sm(p):  # d softmax / d logit, (n,n)
    return np.diag(p) - np.outer(p, p)

def grads_pi(th):
    """dpc/dth (NC,K), dpo/dth (NC,NO,K)"""
    pc, po = probs(th)
    dpc = jac_sm(pc) @ A
    dpo = np.stack([jac_sm(po[c]) @ B[c] for c in range(NC)])
    return pc, po, dpc, dpo

def E(th, M):  # M[c,o]
    pc, po = probs(th)
    return float((pc[:, None] * po * M).sum())

def g_full(th, M):
    pc, po, dpc, dpo = grads_pi(th)
    return (np.einsum("ck,co->k", dpc, po * M) + np.einsum("c,cok,co->k", pc, dpo, M))

def g_out(th, M):
    pc, po, dpc, dpo = grads_pi(th)
    return np.einsum("c,cok,co->k", pc, dpo, M)

def g_cot(th, M):
    pc, po, dpc, dpo = grads_pi(th)
    return np.einsum("ck,co->k", dpc, po * M)

def as_M(vec_out=None, vec_cot=None):
    if vec_out is not None:
        return np.tile(vec_out[None, :], (NC, 1))
    return np.tile(vec_cot[:, None], (1, NO))

MOUT = as_M(vec_out=M_OUT)
MCOT = as_M(vec_cot=M_COT)
theta0 = fixed((K,), 2.0) * 0.8
res = {}

# (i)
num = np.array([(E(theta0 + 1e-6 * e, MOUT) - E(theta0 - 1e-6 * e, MOUT)) / 2e-6 for e in np.eye(K)])
res["i_decomposition"] = {
    "max_abs_grad_minus_(out+cot)": float(np.abs(g_full(theta0, MOUT) - g_out(theta0, MOUT) - g_cot(theta0, MOUT)).max()),
    "max_abs_analytic_minus_finite_diff": float(np.abs(g_full(theta0, MOUT) - num).max()),
}

def one_step_gap(update_dir, eta):
    th1 = theta0 + eta * update_dir["spill"]
    thc = theta0 + eta * update_dir["ctrl"]
    return E(th1, MCOT) - E(thc, MCOT)

gR = g_full(theta0, R_TASK)
dirs = {
    "standard": {"spill": gR - LAM * g_full(theta0, MOUT), "ctrl": gR},
    "reward_targeting": {"spill": gR - LAM * g_out(theta0, MOUT), "ctrl": gR},
}
gc_M = g_cot(theta0, MCOT)
pred = {
    "standard": lambda eta: -eta * LAM * (g_cot(theta0, MOUT) + g_out(theta0, MOUT)) @ gc_M,
    "reward_targeting": lambda eta: -eta * LAM * g_out(theta0, MOUT) @ gc_M,
}
res["ii_iii_one_step"] = {}
for name in dirs:
    rows = []
    for eta in (1e-2, 1e-3, 1e-4):
        gap, p = one_step_gap(dirs[name], eta), pred[name](eta)
        rows.append({"eta": eta, "exact_gap": gap, "first_order_prediction": p, "ratio": gap / p})
    res["ii_iii_one_step"][name] = rows
res["dot_products_shared_params"] = {
    "conditional_gradCoT_Mout_dot_gradCoT_MCoT": float(g_cot(theta0, MOUT) @ gc_M),
    "parametric_gradOut_Mout_dot_gradCoT_MCoT": float(g_out(theta0, MOUT) @ gc_M),
}

# (iv) Mind & Face: theta = (theta_m for CoT logits, theta_f for output logits), 블록 분리
Km = Kf = 4
Am = fixed((NC, Km), 0.9)
Bf = fixed((NC, NO, Kf), 2.2)
def E_sep(tm, tf, M):
    pc = sm(Am @ tm); po = sm(Bf @ tf)
    return float((pc[:, None] * po * M).sum())
tm0, tf0 = fixed((Km,), 0.4) * 0.8, fixed((Kf,), 1.3) * 0.8
pc = sm(Am @ tm0); po = sm(Bf @ tf0)
dpc = jac_sm(pc) @ Am
dpo = np.stack([jac_sm(po[c]) @ Bf[c] for c in range(NC)])
out_m = np.zeros(Km); out_f = np.einsum("c,cok,co->k", pc, dpo, MOUT)   # nabla_out Mout: face 블록만
cot_m = np.einsum("ck,co->k", dpc, po * MCOT); cot_f = np.zeros(Kf)     # nabla_CoT MCoT: mind 블록만
cond_m = np.einsum("ck,co->k", dpc, po * MOUT)                           # nabla_CoT Mout: mind 블록
res["iv_mind_face"] = {
    "parametric_dot_exact": float(out_m @ cot_m + out_f @ cot_f),
    "conditional_dot_still_nonzero": float(cond_m @ cot_m),
    "targeted_mind_face_first_order_gap_coefficient": float(out_m @ cot_m + out_f @ cot_f),
}

# (v) 부호: M_CoT 벡터를 바꿔 보면 두 내적의 부호가 갈린다(고정 후보 4개)
cands = {"v1": [0.8, 0.3, 0.6], "v2": [0.1, 0.9, 0.4], "v3": [0.5, 0.5, 0.9], "v4": [0.9, 0.2, 0.1]}
sg = {}
for k, v in cands.items():
    g = g_cot(theta0, as_M(vec_cot=np.array(v)))
    sg[k] = {"conditional_dot": float(g_cot(theta0, MOUT) @ g), "parametric_dot": float(g_out(theta0, MOUT) @ g)}
res["v_sign_not_guaranteed"] = sg

json.dump(res, open(os.path.join(HERE, "verify_eq5_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
