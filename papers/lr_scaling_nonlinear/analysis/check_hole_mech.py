"""(1) 공개 격자의 구멍(k=11,12 결측)이 최적점 추정을 얼마나 흔드는지: 완전한 격자에서 k=11,12를 지워 다시 적합.
(2) 3차 적합의 잔차 크기. (3) 식 14(AdamW 유효 학습률 식)로 원시 최적 학습률에서 유효 최적 학습률을 계산해 곡률이 줄어드는지 확인.
결과: check_hole_mech_results.json"""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import grid, PARAMS, DATA
from lrfit import cubic_min, quad_coef

csv.field_size_limit(sys.maxsize)
HERE = os.path.dirname(os.path.abspath(__file__))
g = grid()
TOK = 5e5
out = {}

# (1) 구멍 실험
hole = {}
for dim in (512, 768, 1536, 256):
    steps, ks, V = g[dim]
    keep = np.isin(ks, [7, 8, 9, 10, 13, 14, 15, 16])
    full, cut = [], []
    for i, s in enumerate(steps):
        m = np.isfinite(V[i])
        if m.sum() < 8: continue
        b1 = cubic_min(-ks[m].astype(float), V[i][m])[0]
        m2 = m & keep
        b2 = cubic_min(-ks[m2].astype(float), V[i][m2])[0]
        full.append((s * TOK, b1)); cut.append(b2)
    D = np.array([f[0] for f in full]); b1 = np.array([f[1] for f in full]); b2 = np.array(cut)
    d = b2 - b1
    sel = D >= 5e10
    a1 = quad_coef(np.log2(D), b1)[0]; a2 = quad_coef(np.log2(D), b2)[0]
    hole[int(PARAMS[dim] / 1e6)] = {"mean_shift_ge50B": float(d[sel].mean()), "max_abs_shift_ge50B": float(np.abs(d[sel]).max()),
                                      "shift_at_100B": float(d[-1]), "b_full_100B": float(b1[-1]), "b_hole_100B": float(b2[-1]),
                                      "a_full": a1, "a_hole": a2}
out["hole_experiment"] = hole

# (2) 잔차
res = {}
for dim in g:
    steps, ks, V = g[dim]
    sd = []
    for i in range(len(steps)):
        m = np.isfinite(V[i])
        if m.sum() < 6: continue
        x = -ks[m].astype(float); y = V[i][m]
        c = np.polyfit(x, y, 3)
        sd.append(np.sqrt(np.sum((y - np.polyval(c, x)) ** 2) / (m.sum() - 4)))
    res[int(PARAMS[dim] / 1e6)] = {"median_resid_sd": float(np.median(sd)), "max_resid_sd": float(np.max(sd))}
out["cubic_resid_sd"] = res

# (3) 식 14
# 공개 wsd 표의 optimizer_norms_json 열은 비어 있어(검증 행에서) U를 직접 읽을 수 없다.
# 대신 가장 큰 학습률(k=7)의 마지막 행 가중치 노름이 식 24의 평형값 W_inf = U sqrt(eta (1+b1)/(2 lam (1-b1)))에
# 가깝다고 보고 U/sqrt(numel) = c 를 역산한다(감쇠 5000스텝이 끼어 있어 거친 값). 민감도로 c를 흔든다.
b1, lam = 0.95, 0.1
DIM = 512
L = 12
SHAPES = {"attn.c_q": (DIM, DIM), "attn.c_k": (DIM, DIM), "attn.c_v": (DIM, DIM), "attn.c_proj": (DIM, DIM),
          "mlp.c_fc": (4 * DIM, DIM), "mlp.c_proj": (DIM, 4 * DIM)}
numel = np.array([np.prod(v) for v in SHAPES.values()], float)
std = np.array([0.02 / np.sqrt(2 * L) if "c_proj" in k else 0.02 for k in SHAPES])
W0 = std * np.sqrt(numel)

def read_w(dim, k, last=True):
    fn = os.path.join(DATA, "adamw_wsd", f"{dim}_{k}.csv")
    with open(fn, newline="") as f:
        r = csv.reader(f); next(r)
        rows = [x for x in r if len(x) > 4]
    return json.loads(rows[-1 if last else 0][14])

w7 = read_w(DIM, 7)
qkv = np.median([v for k, v in w7.items() if any(t in k for t in ("attn.c_q", "attn.c_k", "attn.c_v"))])
Winf7 = qkv
c_cal = float(Winf7 / np.sqrt(2.0 ** -7 * (1 + b1) / (2 * lam * (1 - b1))) / DIM)
out["mech_calibration"] = {"W_T_k7_qkv_median": float(qkv), "c_cal_U_over_sqrt_numel": c_cal, "W0_qkv": 0.02 * DIM}

def eta_eff_mean(eta, T, W0, U):
    t = np.arange(T, dtype=float)
    W2inf = U ** 2 * eta * (1 + b1) / (2 * lam * (1 - b1))
    e = np.exp(-2 * eta * lam * t)
    den = 1 + (W0 ** 2 / W2inf - 1) * e
    return np.mean(np.sqrt(2 * eta * lam * (1 - b1) / (1 + b1) / den))

def eff_of(eta, T, c):
    U = c * np.sqrt(numel)
    return np.mean([eta_eff_mean(eta, T, w, u) for w, u in zip(W0, U)])

steps, ks, V = g[DIM]
D, b, Ts = [], [], []
for i, s_ in enumerate(steps):
    m = np.isfinite(V[i])
    if m.sum() < 5: continue
    bb = cubic_min(-ks[m].astype(float), V[i][m])[0]
    if np.isfinite(bb): D.append(s_ * TOK); b.append(bb); Ts.append(int(s_))
D = np.array(D); b = np.array(b)
a_raw = quad_coef(np.log2(D), b)[0]
mech = {"a_raw_64M": a_raw, "paper_a_raw_64M": 0.0619, "paper_a_eff_64M": 0.0057, "by_c": {}}
for c in (0.05, c_cal, 0.2, 0.5):
    effl = np.array([np.log2(eff_of(2.0 ** bb, T, c)) for bb, T in zip(b, Ts)])
    a_eff = quad_coef(np.log2(D), effl)[0]
    sl_first = (effl[5] - effl[0]) / (b[5] - b[0]); sl_last = (effl[-1] - effl[-6]) / (b[-1] - b[-6])
    mech["by_c"][f"{c:.3f}"] = {"a_eff_implied": a_eff, "log2eff_5B": float(effl[0]), "log2eff_100B": float(effl[-1]),
                                "dlog_eff_over_dlog_eta_first": float(sl_first), "last": float(sl_last)}
tau = lambda bb: 1 / (2 * 2.0 ** bb * lam)
mech["T_over_tau_at_opt_5B"] = float(Ts[0] / tau(b[0]))
mech["T_over_tau_at_opt_100B"] = float(Ts[-1] / tau(b[-1]))
mech["tau_steps_5B_100B"] = [float(tau(b[0])), float(tau(b[-1]))]
# 모든 N에서 100B 최적점의 2 eta lam T
tt = {}
for dim in g:
    steps_, ks_, V_ = g[dim]
    i = len(steps_) - 1
    m = np.isfinite(V_[i])
    bb = cubic_min(-ks_[m].astype(float), V_[i][m])[0]
    tt[int(PARAMS[dim] / 1e6)] = {"log2eta_100B": bb, "T_over_tau": float(steps_[i] / tau(bb))}
mech["T_over_tau_100B_by_N"] = tt
out["mech_eq14_64M"] = mech
json.dump(out, open(os.path.join(HERE, "check_hole_mech_results.json"), "w"), indent=1, default=float)
print(json.dumps(out["hole_experiment"], indent=0))
print(json.dumps(out["cubic_resid_sd"]))
print(json.dumps(out["mech_calibration"]))
print(json.dumps(mech, indent=0))
