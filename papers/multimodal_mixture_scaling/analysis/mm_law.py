"""식 10(Scaling Laws for Multimodal Data Mixtures)의 적합 도구 모음.

공개 자료 data/validation_results.csv(저자 공개, CC BY 4.0)를 읽어 식 10을 맞춥니다.
numpy와 scipy만 씁니다. 학습·추론은 없습니다.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

MODS = ["text", "vision", "audio"]
# 표 2: 임베딩 포함 총 모수(M)
N_TOTAL = {
    "457M-A259M": 252.7 + 204.7,
    "875M-A429M": 568.3 + 307.0,
    "1.4B-A0.6B": 1010.2 + 409.3,
    "2.9B-A1.1B": 2272.7 + 614.0,
    "4.9B-A1.7B": 4040.0 + 818.7,
    "8.3B-A2.6B": 7181.8 + 1091.6,
    "12.6B-A3.8B": 12600.0,  # 표 2에 없음: 이름의 12.6B를 그대로 씀
}
SCALE_ORDER = ["457M-A259M", "875M-A429M", "1.4B-A0.6B", "2.9B-A1.1B", "4.9B-A1.7B", "8.3B-A2.6B"]

# 계수 순서
# E(3) lnA(3) lnB(3) alpha(3) beta(3) | v: V->T A->T T->V A->V T->A V->A | R*_V R*_A | c(3)
NAMES = (
    [f"E_{m}" for m in MODS] + [f"lnA_{m}" for m in MODS] + [f"lnB_{m}" for m in MODS]
    + [f"alpha_{m}" for m in MODS] + [f"beta_{m}" for m in MODS]
    + ["v_V->T", "v_A->T", "v_T->V", "v_A->V", "v_T->A", "v_V->A"]
    + ["R_V", "R_A"] + [f"c_{m}" for m in MODS]
)
IDX = {n: i for i, n in enumerate(NAMES)}
VSRC = {  # (target) -> [(source index in MODS, name)]
    0: [(1, "v_V->T"), (2, "v_A->T")],
    1: [(0, "v_T->V"), (2, "v_A->V")],
    2: [(0, "v_T->A"), (1, "v_V->A")],
}


def load(path="data/validation_results.csv"):
    df = pd.read_csv(path)
    df["N"] = df["model"].map(N_TOTAL) * 1e6
    return df


def points(df, h_mode="phase", extra_text=0.0):
    """(런, 모달리티) 단위 적합 점을 만듭니다. 학습 토큰이 있는 모달리티만 씁니다.

    h_mode='phase': 혼합 비율을 그 런의 학습 토큰으로 계산(유지 사전학습은 사전학습 단계만).
    extra_text: 유지 사전학습 런에 더할 앞선 텍스트 토큰(B). 논문은 합계(100B+)를 쓴다고 함.
    """
    rows = []
    for _, r in df.iterrows():
        tok = np.array([r.text_tokens_B, r.vision_tokens_B, r.audio_tokens_B], float)
        uniq = np.array([r.text_tokens_B, r.vision_unique_tokens_B, r.audio_unique_tokens_B], float)
        if r.family == "heldout_cpt":
            tok = tok + np.array([extra_text, 0, 0])
            uniq = uniq + np.array([extra_text, 0, 0])
        h = tok / tok.sum()
        loss = [r.loss_text, r.loss_vision, r.loss_audio]
        for m in range(3):
            if tok[m] > 0:
                rows.append(dict(run=r.name, model=r.model, family=r.family, split=r.split,
                                 N=r.N, m=m, h=h[m], hv=h.copy(), Dunq=uniq[m] * 1e9,
                                 rr=tok[m] / uniq[m], loss=loss[m], exp=r.experiment))
    return rows


def pack(rows):
    return dict(
        N=np.array([x["N"] for x in rows]),
        m=np.array([x["m"] for x in rows]),
        hv=np.array([x["hv"] for x in rows]),
        Dunq=np.array([x["Dunq"] for x in rows]),
        rr=np.array([x["rr"] for x in rows]),
        y=np.log(np.array([x["loss"] for x in rows])),
    )


def predict(th, P, drop=()):
    """식 10의 예측 손실. drop에 'transfer', 'capacity', 'repetition'을 넣으면 그 항을 끕니다."""
    m = P["m"]
    E = th[0:3][m]; A = np.exp(th[3:6])[m]; B = np.exp(th[6:9])[m]
    al = th[9:12][m]; be = th[12:15][m]
    v = th[15:21]; R = np.array([1.0, th[21], th[22]])[m]; c = th[23:26][m]
    hv = P["hv"]
    hm = hv[np.arange(len(m)), m]
    g = np.zeros(len(m))
    if "transfer" not in drop:
        for t, srcs in VSRC.items():
            sel = m == t
            for s, nm in srcs:
                g[sel] += th[IDX[nm]] * hv[sel, s]
    cap = np.zeros(len(m)) if "capacity" in drop else c * (1 - hm)
    rr = P["rr"]
    if "repetition" in drop:
        phi = np.ones(len(m))
    else:
        Rs = np.where(m == 0, 1.0, R)
        phi = 1 + Rs * (1 - np.exp(-(rr - 1) / Rs))
        phi = np.where(m == 0, 1.0, phi)
    Neff = P["N"] * np.exp(cap)
    Deff = P["Dunq"] * phi * np.exp(g)
    return E + A / Neff ** al + B / Deff ** be


def bounds(drop=()):
    lo = np.array([0.0] * 3 + [-30] * 3 + [-30] * 3 + [0.02] * 3 + [0.02] * 3 + [-6] * 6 + [0.05, 0.05] + [-8] * 3)
    hi = np.array([6.0] * 3 + [40] * 3 + [40] * 3 + [6.0] * 3 + [6.0] * 3 + [6] * 6 + [60, 60] + [8] * 3)
    return lo, hi


def free_mask(drop=()):
    f = np.ones(len(NAMES), bool)
    if "transfer" in drop:
        f[15:21] = False
    if "capacity" in drop:
        f[23:26] = False
    if "repetition" in drop:
        f[21:23] = False
    return f


def init(rng, ymin):
    th = np.zeros(len(NAMES))
    th[0:3] = rng.uniform(0.3, 0.9, 3) * np.exp(ymin)
    th[3:6] = rng.uniform(5, 25, 3)
    th[6:9] = rng.uniform(5, 25, 3)
    th[9:12] = rng.uniform(0.2, 0.8, 3)
    th[12:15] = rng.uniform(0.2, 0.8, 3)
    th[15:21] = rng.uniform(-0.5, 0.2, 6)
    th[21:23] = rng.uniform(0.5, 3, 2)
    th[23:26] = rng.uniform(-1.0, 0.0, 3)
    return th


def fit(P, drop=(), n_start=12, seed=0, delta=1e-3, th0=None, fixed=None):
    """log 손실에 Huber 손실(L-BFGS 대신 신뢰 영역 최소제곱의 Huber). 여러 시작점 중 최소를 고름."""
    lo, hi = bounds(drop)
    free = free_mask(drop)
    if fixed is not None:
        free = free.copy()
        for k in fixed:
            free[IDX[k]] = False
    ymin = float(np.min(P["y"]))
    rng = np.random.default_rng(seed)
    best, allres = None, []
    starts = [init(rng, ymin) for _ in range(n_start)]
    if th0 is not None:
        starts = [th0] + starts
    for s in starts:
        s = np.clip(s, lo + 1e-6, hi - 1e-6)
        base = s.copy()
        if fixed is not None:
            for k, val in fixed.items():
                base[IDX[k]] = val
        def f(x):
            th = base.copy(); th[free] = x
            return predict_log(th, P, drop) - P["y"]
        try:
            r = least_squares(f, base[free], bounds=(lo[free], hi[free]), loss="huber", f_scale=delta,
                              method="trf", x_scale="jac", max_nfev=400)
        except Exception:
            continue
        th = base.copy(); th[free] = r.x
        allres.append((r.cost, th))
        if best is None or r.cost < best[0]:
            best = (r.cost, th)
    return best[1], best[0], allres


def predict_log(th, P, drop=()):
    return np.log(np.maximum(predict(th, P, drop), 1e-9))


def metrics(th, P, drop=(), mask=None):
    e = predict_log(th, P, drop) - P["y"]
    rel = np.exp(e) - 1
    if mask is not None:
        e, rel = e[mask], rel[mask]
    return dict(rmse_log=float(np.sqrt(np.mean(e ** 2))), max_rel=float(np.max(np.abs(rel))),
                mean_abs_rel=float(np.mean(np.abs(rel))), n=int(len(e)))


def uni_init(rows, n_grid=40, seed=0):
    """단일 모달리티 런(h=1, r=1)만으로 Chinchilla 꼴을 맞춰 결합 적합의 시작점을 만듭니다."""
    rng = np.random.default_rng(seed)
    th = np.zeros(len(NAMES))
    th[15:21] = 0.0; th[21:23] = 1.0; th[23:26] = 0.0
    for m in range(3):
        sel = [x for x in rows if x["m"] == m and abs(x["h"] - 1) < 1e-9]
        N = np.array([x["N"] for x in sel]); D = np.array([x["Dunq"] for x in sel]); y = np.log([x["loss"] for x in sel])
        best = None
        for _ in range(n_grid):
            p0 = np.array([rng.uniform(0.3, 0.9) * np.exp(y.min()), rng.uniform(3, 25), rng.uniform(3, 25),
                           rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)])
            lo = [0, -30, -30, 0.02, 0.02]; hi = [6, 40, 40, 4, 4]
            f = lambda p: np.log(p[0] + np.exp(p[1]) / N ** p[3] + np.exp(p[2]) / D ** p[4]) - y
            try:
                r = least_squares(f, np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6), bounds=(lo, hi), loss="huber", f_scale=1e-3, x_scale="jac", max_nfev=500)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        th[m] = best.x[0]; th[3 + m] = best.x[1]; th[6 + m] = best.x[2]; th[9 + m] = best.x[3]; th[12 + m] = best.x[4]
    return th
