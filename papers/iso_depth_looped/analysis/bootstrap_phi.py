"""phi의 구간: 셀 블록 부트스트랩(논문 G.2 방식), 점 단위 부트스트랩, 셀/예산 잭나이프, Huber 목적함수 프로파일.
결과: bootstrap_phi_results.json   (BLAS 1스레드, tools/memguard.sh 1024로 실행)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawlib as L
here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261224)
X = L.arr(L.load_main('formula'))
th0, f0, pred, Xs0, y0 = L.fit(L.power, X, 1, [(-3, 3)], nstart=40)
phi0 = float(th0[5])
def sub(X, idx): return {k: v[idx] for k, v in X.items()}
def refit(Xb, nstart=3, seed=0):
    th, f, *_ = L.fit(L.power, Xb, 1, [(-3, 3)], nstart=nstart, seed=seed, x0s=[th0])
    return th
cell = X['b'] * 4 + np.log2(X['r'])
cells = [np.where(cell == c)[0] for c in range(24)]
res = dict(phi_hat=phi0, theta_hat=[float(t) for t in th0])
# 1) 셀 블록 부트스트랩 200
ph = []; al = []; be = []
for i in range(200):
    pick = rng.integers(0, 24, 24)
    idx = np.concatenate([cells[c] for c in pick])
    th = refit(sub(X, idx), seed=i); ph.append(th[5]); al.append(th[1]); be.append(th[3])
ph = np.array(ph)
res['cell_block_bootstrap'] = dict(n=200, ci95=[float(np.percentile(ph, 2.5)), float(np.percentile(ph, 97.5))], sd=float(ph.std()), min=float(ph.min()), max=float(ph.max()),
    frac_phi_le_0=float(np.mean(ph <= 0)), frac_phi_ge_1=float(np.mean(ph >= 1)), corr_phi_alpha=float(np.corrcoef(ph, al)[0, 1]), corr_phi_beta=float(np.corrcoef(ph, be)[0, 1]),
    ci95_contains_paper_0p459=bool(np.percentile(ph, 2.5) <= 0.459 <= np.percentile(ph, 97.5)))
# 2) 점 단위 부트스트랩 200
ph2 = []
for i in range(200):
    idx = rng.integers(0, 116, 116)
    ph2.append(refit(sub(X, idx), seed=1000 + i)[5])
ph2 = np.array(ph2)
res['cell_block_samples'] = [float(x) for x in ph]
res['point_bootstrap'] = dict(n=200, ci95=[float(np.percentile(ph2, 2.5)), float(np.percentile(ph2, 97.5))], sd=float(ph2.std()))
# 3) 잭나이프: 셀 하나 제외(24), 예산 하나 제외(6), 구조 하나 제외(r 하나, 3개 looped만)
jc = [float(refit(sub(X, np.concatenate([cells[c] for c in range(24) if c != k])), seed=k)[5]) for k in range(24)]
res['jackknife_cell'] = dict(values=jc, min=min(jc), max=max(jc), se=float(np.sqrt(23 / 24 * np.sum((np.array(jc) - np.mean(jc)) ** 2))))
res['leave_budget'] = [float(refit(sub(X, X['b'] != b), seed=50 + b)[5]) for b in range(6)]
res['leave_r'] = {str(r): float(refit(sub(X, X['r'] != r), seed=70 + r)[5]) for r in (2, 4, 8)}
# 4) Huber 목적함수 프로파일(논문 0.459 근방)
prof = []
for p in (0.38, 0.40, 0.42, 0.433, 0.45, 0.459, 0.48, 0.50, 0.53):
    th, f, *_ = L.fit(lambda q, No, Nr, r, p=p: No + Nr * r ** p, X, 0, [], nstart=10)
    prof.append(dict(phi=p, huber_obj=float(f)))
res['huber_profile'] = prof; res['huber_opt'] = float(f0)
json.dump(res, open(os.path.join(here, 'bootstrap_phi_results.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('theta_hat',)}, indent=1)[:3500])
