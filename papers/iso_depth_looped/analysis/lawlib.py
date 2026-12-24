"""iso-depth 법칙 재적합 공용 함수 (numpy, scipy). 점은 extract_points.py가 읽은 116점."""
import math, os, json
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import extract_points as ep

V = 32064          # 패딩된 어휘 (표 4)
T = 2048
LEFF = 20

def counts(s, r):
    """(Nonce, Nrec) 비임베딩 파라미터. 3.1절: nb=12d^2, ni=2d^2, (prelude,coda)=(2,2)."""
    d = 64 * s; nb = 12 * d * d; ni = 2 * d * d
    if r == 1:
        return LEFF * nb, 0.0
    return 4 * nb, (16 // r) * nb + ni

def tokens(C, s, r):
    """D = C / F_train. F_train = 6(Nonce + r Nrec) + 12*LEFF*d*T (주의 행렬곱) + 6dV (unembedding). 3.1절 설명 기반 재구성."""
    d = 64 * s
    no, nr = counts(s, r)
    F = 6 * (no + r * nr) + 12 * LEFF * d * T + 6 * d * V
    return C / F

def load_main(dmode='formula'):
    """dmode='formula': D=C/F 재구성. dmode='t7': r=1 셀은 표 7의 공개 토큰 수, r>1은 표 7 값 x F(1)/F(r) (표 7은 3자리 반올림)."""
    rows = ep.main()[0]
    out = []
    for q in rows:
        no, nr = counts(q['s'], q['r'])
        D = tokens(q['C'], q['s'], q['r'])
        if dmode == 't7':
            D = ep.T7D[q['s']][q['b']] * 1e9 * tokens(q['C'], q['s'], q['r']) / tokens(q['C'], q['s'], 1)
        out.append(dict(b=q['b'], C=q['C'], s=q['s'], r=q['r'], No=no, Nr=nr, N=no + nr, D=D, L=q['L']))
    return out

def arr(rows):
    return {k: np.array([x[k] for x in rows], float) for k in ('b', 's', 'r', 'No', 'Nr', 'N', 'D', 'L', 'C')}

# ---- 법칙 ----
# 매개변수 th = (a, alpha, b, beta, e, phi)  (A=e^a, B=e^b, E=e^e)
def neff_power(No, Nr, r, phi):
    return No + r ** phi * Nr

def make_pred(form):
    """form별 log-손실 예측(LSE). th의 마지막 원소들이 형태 모수."""
    def f(th, X):
        a, al, b, be, e = th[:5]
        ne = form(th[5:], X['No'], X['Nr'], X['r'])
        return logsumexp(np.stack([a - al * np.log(ne), b - be * np.log(X['D']), np.full_like(ne, e)]), axis=0)
    return f

def huber(res, delta=1e-3):
    ab = np.abs(res)
    return np.where(ab <= delta, 0.5 * res ** 2, delta * (ab - 0.5 * delta))

def fit(form, X, nshape, shape_box, nstart=60, seed=0, x0s=None, nm=1e6):
    """Huber(delta=1e-3) on log-loss, L-BFGS-B 다중 시작. 반환: best th, 목적함수.
    N, D는 1e6, 1e9 단위로 스케일(수치 안정)."""
    pred = make_pred(form)
    Xs = dict(X); Xs['No'] = X['No'] / nm; Xs['Nr'] = X['Nr'] / nm; Xs['D'] = X['D'] / 1e9
    y = np.log(X['L'])
    obj = lambda th: float(np.sum(huber(pred(th, Xs) - y)))
    box = [(-5, 35), (0, 2.5), (-5, 35), (0, 2.5), (-3, 2)] + list(shape_box)
    rng = np.random.default_rng(seed)
    best = None
    starts = list(x0s or [])
    for _ in range(nstart):
        starts.append([rng.uniform(lo, hi) if i < 5 else rng.uniform(*box[i]) for i, (lo, hi) in enumerate(box)] if False else
                      [rng.uniform(0, 8), rng.uniform(0.05, 0.6), rng.uniform(0, 8), rng.uniform(0.05, 0.6), rng.uniform(0, 1)] +
                      [rng.uniform(*box[5 + j]) for j in range(nshape)])
    for x0 in starts:
        try:
            r_ = minimize(obj, x0, method='L-BFGS-B', bounds=box, options=dict(maxiter=3000, ftol=1e-15, gtol=1e-12))
        except Exception:
            continue
        if best is None or r_.fun < best[1]:
            best = (r_.x, r_.fun)
    th, f = best
    return th, f, pred, Xs, y

def summarize(th, pred, Xs, y, X):
    res = y - pred(th, Xs)   # log-손실 잔차
    Lh = np.exp(pred(th, Xs))
    rl = X['L'] - Lh         # 손실(nats) 잔차
    ss = np.sum((X['L'] - X['L'].mean()) ** 2)
    return dict(rmse_nats=float(np.sqrt(np.mean(rl ** 2))), maxabs_nats=float(np.max(np.abs(rl))), r2=float(1 - np.sum(rl ** 2) / ss),
                mean_res_by_r={int(r): float(rl[X['r'] == r].mean()) for r in (1, 2, 4, 8)})

power = lambda p, No, Nr, r: No + r ** p[0] * Nr
