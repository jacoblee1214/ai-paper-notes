"""phi의 민감도: (a) 임베딩·unembedding 모수(2Vd)를 1회 사용 모수로 N_once에 포함, (b) 작은 폭(s<=8, s<=10) 제외, (c) D 재구성 변형. 결과: robust_variants_results.json"""
import json, os, sys, math
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import lawlib as L
out = {}
def fit_phi(X, nstart=40):
    th, f, pred, Xs, y = L.fit(L.power, X, 1, [(-3, 3)], nstart=nstart)
    s = L.summarize(th, pred, Xs, y, X)
    return dict(phi=float(th[5]), alpha=float(th[1]), beta=float(th[3]), E=float(math.exp(th[4])), rmse=s['rmse_nats'], r2=s['r2'], n=int(len(y)))
rows = L.load_main('formula'); X = L.arr(rows)
out['baseline'] = fit_phi(X)
Xe = dict(X); Xe['No'] = X['No'] + 2 * L.V * 64 * np.array([q['s'] for q in rows])
Xe['N'] = Xe['No'] + X['Nr']
out['embeddings_in_Nonce'] = fit_phi(Xe)
for smin in (8, 10):
    m = np.array([q['s'] for q in rows]) > smin
    out[f'drop_s_le_{smin}'] = fit_phi({k: v[m] for k, v in X.items()})
# 마지막 예산 제외 / 첫 예산 제외
out['drop_b0'] = fit_phi({k: v[X['b'] != 0] for k, v in X.items()})
# Huber 대신 제곱오차(최소제곱)
from scipy.optimize import least_squares
Xs = dict(X); Xs['No'] = X['No'] / 1e6; Xs['Nr'] = X['Nr'] / 1e6; Xs['D'] = X['D'] / 1e9
pred = L.make_pred(L.power); y = np.log(X['L'])
th0 = np.array(json.load(open(os.path.join(here, 'bootstrap_phi_results.json')))['theta_hat'])
r = least_squares(lambda t: pred(t, Xs) - y, th0, bounds=([-5, 0, -5, 0, -3, -3], [35, 2.5, 35, 2.5, 2, 3]))
out['least_squares_log'] = dict(phi=float(r.x[5]), alpha=float(r.x[1]), beta=float(r.x[3]), rmse=float(np.sqrt(np.mean((np.exp(pred(r.x, Xs)) - X['L']) ** 2))))
json.dump(out, open(os.path.join(here, 'robust_variants_results.json'), 'w'), indent=1)
for k, v in out.items(): print(k, {a: round(b, 4) for a, b in v.items()})
