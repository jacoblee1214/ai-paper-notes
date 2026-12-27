"""부록 C의 AdamW 가중치 노름 재귀(식 21)를 직접 반복해 닫힌 식(식 22, 23, 24)과 식 14, 15, 16의 기울기를 검산한다.
결과: check_eq23_results.json (스칼라 반복만, 학습 없음)"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
b1, lam, U, W0 = 0.95, 0.1, 48.6, 10.24   # U, W0는 64M 모델 q,k,v 행렬 규모(조정치, check_hole_mech.py 참고)
out = {"recursion_vs_closed": []}
for k in (8, 10, 12, 14):
    eta = 2.0 ** -k
    a = 1 - eta * lam
    T = 200000
    W2 = W0 ** 2
    for t in range(T):
        W2 = a * a * W2 + eta ** 2 * (1 + a * b1) / (1 - a * b1) * U ** 2   # 식 21
    exact22 = eta ** 2 / (1 - a * a) * (1 + a * b1) / (1 - a * b1) * U ** 2 * (1 - a ** (2 * T)) + W0 ** 2 * a ** (2 * T)
    approx23 = eta / (2 * lam) * (1 + b1) / (1 - b1) * U ** 2 * (1 - np.exp(-2 * eta * lam * T)) + W0 ** 2 * np.exp(-2 * eta * lam * T)
    out["recursion_vs_closed"].append({"log2eta": -k, "W_T_recursion": float(np.sqrt(W2)), "eq22": float(np.sqrt(exact22)),
                                       "eq23": float(np.sqrt(approx23)), "rel_err_22": float(abs(np.sqrt(W2) / np.sqrt(exact22) - 1)),
                                       "rel_err_23": float(abs(np.sqrt(approx23) / np.sqrt(W2) - 1))})
# 식 14의 두 영역 기울기: d log eta_eff / d log eta
def eff(eta, t):
    W2inf = U ** 2 * eta * (1 + b1) / (2 * lam * (1 - b1))
    return np.sqrt(2 * eta * lam * (1 - b1) / (1 + b1) / (1 + (W0 ** 2 / W2inf - 1) * np.exp(-2 * eta * lam * t)))
sl = {}
for label, eta0, t in (("equilibrium_t=1e6_eta=2^-8", 2.0 ** -8, 1e6), ("pre_eq_t=10_eta=2^-14", 2.0 ** -14, 10.0)):
    h = 1e-3
    s = (np.log2(eff(eta0 * 2 ** h, t)) - np.log2(eff(eta0 * 2 ** -h, t))) / (2 * h)
    sl[label] = float(s)
out["slope_dlog_eff_dlog_eta"] = sl
json.dump(out, open(os.path.join(HERE, "check_eq23_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
