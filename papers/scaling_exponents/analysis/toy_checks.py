"""표 1의 지수와 Adam-atan2를 작은 토이로 확인한다(학습 없음).

A. 초기화 시점 기울기 크기의 폭 기울기 (표 1 "기울기" 열), 선형 MLP 폭 128-2048
B. 한 스텝 갱신(배치 1) 뒤 활성 변화의 폭 기울기: 표 1의 완전 정렬·무정렬 학습률로 SGD, Adam(첫 스텝 = 부호), Adam+매개변수 크기 곱
C. 정렬 비율 A = log_{fan-in}(||Wz||_rms / (||W||_rms ||z||_rms))의 유한 크기 거동
D. atan2 갱신의 크기 불변성, 첫 스텝 크기, Adam epsilon 대비
E. 폭 128 -> 16384에서 층별 기울기 감소 배율 (표 1 기울기 열)

모델 학습·데이터 없음. 가장 큰 행렬은 2048x2048(float64, 32 MB). 수 초-수십 초, 메모리 약 200 MB 이하.
출력: toy_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

import exponent_solver as X

HERE = Path(__file__).resolve().parent
WIDTHS = [128, 256, 512, 1024, 2048]
D_IN, D_OUT, NH = 8, 4, 2
SEEDS = [0, 1, 2]
ETA0 = 0.02
PARS = list(X.PARAMS)


def init(par, n, rng):
    a, b = X.PARAMS[par]["a"], X.PARAMS[par]["b"]
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    shapes = [(n, D_IN)] + [(n, n)] * NH + [(D_OUT, n)]
    kinds = [0] + [1] * NH + [2]
    W = [rng.normal(0, n ** (-b[k]), s) for s, k in zip(shapes, kinds)]
    return W, [a[k] for k in kinds], kinds


def forward(W, A, n, x):
    zs = []
    z = x
    for w, a in zip(W, A):
        z = (n ** (-a)) * (w @ z)
        zs.append(z)
    return zs


def grads(W, A, n, x, zs, y):
    delta = zs[-1] - y
    g = [None] * len(W)
    inputs = [x] + zs[:-1]
    for i in reversed(range(len(W))):
        g[i] = (n ** (-A[i])) * np.outer(delta, inputs[i])
        delta = (n ** (-A[i])) * (W[i].T @ delta)
    return g


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def one_step(par, opt, al, n, seed):
    rng = np.random.default_rng(1000 * seed + n)
    W, A, kinds = init(par, n, rng)
    x = np.random.default_rng(seed).choice([-1.0, 1.0], D_IN)  # 폭과 무관한 같은 입력 (|x|_rms = 1)
    y = np.ones(D_OUT)
    zs0 = forward(W, A, n, x)
    g = grads(W, A, n, x, zs0, y)
    c = [float(v) for v in X.LR_TABLE[(opt, al)][par]]
    # Adam+매개변수 크기 곱은 표 1에서 adafactor 열
    W1 = []
    for i, w in enumerate(W):
        eta = ETA0 * n ** (-c[kinds[i]])
        if opt == "sgd":
            dw = -eta * g[i]
        elif opt == "adam":
            dw = -eta * np.sign(g[i])
        else:
            dw = -eta * rms(w) * np.sign(g[i])
        W1.append(w + dw)
    zs1 = forward(W1, A, n, x)
    out = dict(
        grad_rms=[rms(gi) for gi in g],
        act_rms=[rms(z) for z in zs0[:-1]],
        act_rms_after=[rms(z) for z in zs1[:-1]],
        dzL=rms(zs1[-2] - zs0[-2]),
        dlogit=rms(zs1[-1] - zs0[-1]),
        logit0=rms(zs0[-1]),
    )
    return out


def slope(ns, vals):
    return float(np.polyfit(np.log2(ns), np.log2(np.maximum(vals, 1e-300)), 1)[0])


def main():
    res = {}
    # A. 초기화 기울기
    grad_tab = []
    for par in PARS:
        runs = {n: [one_step(par, "adam", "full", n, s) for s in SEEDS] for n in WIDTHS}
        sl = []
        for li in range(NH + 2):
            sl.append(slope(WIDTHS, [np.mean([r["grad_rms"][li] for r in runs[n]]) for n in WIDTHS]))
        meas = dict(embedding=sl[0], hidden=float(np.mean(sl[1:1 + NH])), readout=sl[-1])
        paper = [-float(v) for v in X.GRAD_TABLE[par]]
        grad_tab.append(dict(parameterization=par, measured_slope=meas, paper_slope=dict(embedding=paper[0], hidden=paper[1], readout=paper[2]),
                             max_abs_diff=max(abs(meas["embedding"] - paper[0]), abs(meas["hidden"] - paper[1]), abs(meas["readout"] - paper[2]))))
        # 초기 활성이 폭에 무관한지
        res.setdefault("init_activation_slopes", {})[par] = dict(
            hidden=slope(WIDTHS, [np.mean([r["act_rms"][NH] for r in runs[n]]) for n in WIDTHS]),
            logit=slope(WIDTHS, [np.mean([r["logit0"] for r in runs[n]]) for n in WIDTHS]))
    res["init_gradient_slopes"] = grad_tab

    # B. 한 스텝 뒤 활성 변화
    step = []
    for opt in ("sgd", "adam", "adafactor"):
        for al in ("full", "none"):
            for par in PARS:
                runs = {n: [one_step(par, opt, al, n, s) for s in SEEDS] for n in WIDTHS}
                dz = [float(np.mean([r["dzL"] for r in runs[n]])) for n in WIDTHS]
                dl = [float(np.mean([r["dlogit"] for r in runs[n]])) for n in WIDTHS]
                act1 = [float(np.mean([r["act_rms_after"][NH] for r in runs[n]])) for n in WIDTHS]
                step.append(dict(optimizer=opt, alignment=al, parameterization=par,
                                 slope_dzL=slope(WIDTHS, dz), slope_dlogit=slope(WIDTHS, dl), slope_act_after=slope(WIDTHS, act1),
                                 dzL_at_128_2048=[dz[0], dz[-1]], dlogit_at_128_2048=[dl[0], dl[-1]]))
    res["one_step_slopes"] = step

    # C. 정렬 비율
    rng = np.random.default_rng(0)
    arows = []
    for n in (128, 512, 2048, 8192):
        z = rng.normal(0, 1, n)
        out = {}
        for kappa in (0.0, 0.02, 0.1, 0.5, 1.0):
            m = 64  # 행 수(fan-out)는 64로 줄여 메모리를 아낀다
            W = rng.normal(0, 1, (m, n)) + kappa * np.ones((m, 1)) * z[None, :] * (n ** 0.0)
            ratio = rms(W @ z) / (rms(W) * rms(z))
            out[f"kappa={kappa}"] = math.log(ratio) / math.log(n)
        arows.append(dict(fan_in=n, **out))
    res["alignment_ratio"] = arows

    # D. atan2
    d = {}
    gs = [1e-6, 1e-8, 1e-9, 1e-10, 1e-12]
    first = []
    for g in gs:
        adam = g / (abs(g) + 1e-9)  # 첫 스텝 m=g, v=g^2 (편향 보정 후), eps=1e-9
        at11 = math.atan2(g, abs(g))
        at127 = 1.27 * math.atan2(g, abs(g))
        first.append(dict(grad=g, adam_eps1e9=adam, atan2_a1b1=at11, atan2_a1p27=at127))
    d["first_step"] = first
    # 크기 불변성: 같은 기울기 수열을 lambda배
    rng = np.random.default_rng(1)
    base = rng.normal(0.3, 1.0, (10, 1000))
    b1, b2 = 0.9, 0.98

    def run(seq, rule):
        m = np.zeros(seq.shape[1])
        v = np.zeros(seq.shape[1])
        u = None
        for t, gt in enumerate(seq, 1):
            m = b1 * m + (1 - b1) * gt
            v = b2 * v + (1 - b2) * gt * gt
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            u = rule(mh, vh)
        return u

    adam_eps = lambda mh, vh: mh / (np.sqrt(vh) + 1e-9)
    adam_0 = lambda mh, vh: mh / np.sqrt(vh)
    atan = lambda mh, vh: np.arctan2(mh, np.sqrt(vh))
    inv = []
    for lam in (1.0, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15):
        seq = base * lam
        inv.append(dict(scale=lam,
                        rms_adam_eps1e9=rms(run(seq, adam_eps)), rms_adam_eps0=rms(run(seq, adam_0)), rms_atan2=rms(run(seq, atan)),
                        max_atan2_dev_from_scale1=float(np.max(np.abs(run(seq, atan) - run(base, atan)))),
                        max_atan2_abs=float(np.max(np.abs(run(seq, atan))))))
    d["scale_invariance_10step"] = inv
    # 작은 각 근사 오차
    d["small_angle"] = [dict(x=x, atan_over_x=math.atan(x) / x) for x in (0.01, 0.1, 0.3, 0.5, 1.0, 2.0)]
    d["table_c4"] = [dict(b=b, a=1 / math.atan(1 / b)) for b in (1, 2, 4, 8, 16, 32)]
    d["max_update_a1b1"] = math.pi / 2
    # 평형 근처(SNR 0.3) 기울기에서 atan2 / Adam(eps=0) 갱신 크기 비
    rng = np.random.default_rng(2)
    ratios = {}
    for mu in (0.0, 0.3, 1.0):
        seq = rng.normal(mu, 1.0, (200, 2000))
        ua, ub = run(seq, atan), run(seq, adam_0)
        ratios[f"mean_signal={mu}"] = dict(rms_ratio_atan2_over_adam=rms(ua) / rms(ub), max_abs_adam=float(np.max(np.abs(ub))), max_abs_atan2=float(np.max(np.abs(ua))))
    d["steady_state_ratio"] = ratios
    res["atan2"] = d

    # E. 폭 128 -> 16384 층별 기울기 감소 배율
    shr = []
    for par in PARS:
        g = [float(v) for v in X.GRAD_TABLE[par]]
        shr.append(dict(parameterization=par, embedding=2 ** (-7 * g[0]), hidden=2 ** (-7 * g[1]), readout=2 ** (-7 * g[2])))
    res["gradient_shrink_128_to_16384"] = shr

    (HERE / "toy_checks_results.json").write_text(json.dumps(res, indent=1))
    print("A 초기 기울기 기울기 최대 차이:", [(r["parameterization"], round(r["max_abs_diff"], 3)) for r in grad_tab])
    print("초기 활성 기울기:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res["init_activation_slopes"].items()})
    for r in step:
        print(f"B {r['optimizer']:9s} {r['alignment']:4s} {r['parameterization']:9s} dzL {r['slope_dzL']:+.2f} dlogit {r['slope_dlogit']:+.2f} act_after {r['slope_act_after']:+.2f}")
    for r in arows:
        print("C", r)
    print("D", json.dumps(d["first_step"][:3]))
    for r in inv:
        print("D inv", r)
    print("D", d["steady_state_ratio"], d["table_c4"][:2], d["small_angle"])
    for r in shr:
        print("E", r)


if __name__ == "__main__":
    main()
