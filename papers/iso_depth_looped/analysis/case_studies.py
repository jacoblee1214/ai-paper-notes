"""표 3 재적합: 기준선(완전 BPTT, 하위 4개 예산), truncated BPTT, hyperconnections. 그림 5의 점에서 읽음.
Delta phi의 구간은 셀 블록 부트스트랩(r=1 셀은 공유)으로 낸다. 결과: case_studies_results.json"""
import json, os, sys, math
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import lawlib as L, extract_points as ep, extract_case_points as ec
rng = np.random.default_rng(1224)
K = 2
def F_extra(s, layers=20): d = 64 * s; return 12 * layers * d * L.T + 6 * d * L.V
def build(variant, s, r, C):
    d = 64 * s; nb = 12 * d * d; ni = 2 * d * d
    if r == 1:
        return 20 * nb, 0.0, C / (6 * 20 * nb + F_extra(s))
    lr = 16 // r
    if variant == 'hc':
        No, Nr = 4 * nb, lr * nb          # 주입 층을 hyperconnection 혼합으로 대체(혼합 모수는 r(K^2+2K) 스칼라로 무시)
        F = 6 * (No + r * Nr) + F_extra(s) + 6 * r * (K * K + 2 * K) * d
    elif variant == 'trunc':
        rb = math.ceil(r / 2)
        No, Nr = 4 * nb, lr * nb + ni
        # 식 6: 분리된 반복은 순전파만(2), 나머지는 6. 주의 행렬곱도 같은 비율로(4 vs 12) 계산.
        attn_rec = 12 * lr * d * L.T; attn_once = 12 * 4 * d * L.T
        F = (2 * (r - rb) + 6 * rb) * Nr + 6 * No + (r - rb) * attn_rec / 3 + rb * attn_rec + attn_once + 6 * d * L.V
    else:
        No, Nr = 4 * nb, lr * nb + ni
        F = 6 * (No + r * Nr) + F_extra(s)
    return No, Nr, C / F
def table(variant, pts):
    rows = []
    for q in pts:
        if q['snap_err'] > 0.02: continue
        C = ep.BUDGETS[q['b']]
        if q['r'] == 1: No, Nr, D = build('full', q['s'], 1, C)
        else: No, Nr, D = build(variant, q['s'], q['r'], C)
        rows.append(dict(b=q['b'], s=q['s'], r=q['r'], No=No, Nr=Nr, N=No + Nr, D=D, L=q['L'], C=C))
    return rows
def fit_phi(X, nstart=40, x0=None, seed=0):
    th, f, pred, Xs, y = L.fit(L.power, X, 1, [(-3, 3)], nstart=nstart, seed=seed, x0s=[x0] if x0 is not None else None)
    return th, L.summarize(th, pred, Xs, y, X)
def sub(X, m): return {k: v[m] for k, v in X.items()}
if __name__ == '__main__':
    case = ec.read()
    main = [q for q in L.load_main('formula') if q['b'] <= 3]
    sets = {'base': L.arr(main), 'trunc': L.arr(table('trunc', case['trunc'])), 'hc': L.arr(table('hc', case['hc']))}
    # 계산 점검: 표 5 (s=10, r=4, C=1e18): 선형 955M, hyperconnections 973M 토큰
    chk = {'lin_D_M': build('full', 10, 4, 1e18)[2] / 1e6, 'hc_D_M': build('hc', 10, 4, 1e18)[2] / 1e6}
    ratios = [build('trunc', s, r, C)[2] / build('full', s, r, C)[2] for s in (10, 20, 34) for r in (2, 4, 8) for C in (1e18,)]
    chk['trunc_D_ratio_range'] = [min(ratios), max(ratios)]
    out = dict(check=chk, n={k: int(len(v['L'])) for k, v in sets.items()})
    fits = {}
    def f(name, X, ex=None):
        th, s = fit_phi(X); fits[name] = th; out[name] = dict(phi=float(th[5]), alpha=float(th[1]), beta=float(th[3]), E=float(math.exp(th[4])), r2=s['r2'], rmse=s['rmse_nats'], n=int(len(X['L'])))
        return th
    f('base', sets['base']); f('trunc', sets['trunc']); f('trunc_excl_r2', sub(sets['trunc'], sets['trunc']['r'] != 2)); f('hc', sets['hc'])
    # Delta phi 부트스트랩
    def cells_of(X, r_in): 
        key = X['b'] * 4 + np.log2(X['r']); return {int(c): np.where(key == c)[0] for c in np.unique(key) if int(c) % 4 in r_in}
    B = 120; d_tr = []; d_hc = []; p_b = []; p_tr = []; p_hc = []
    cl = {k: cells_of(v, {1, 2, 3}) for k, v in sets.items()}
    r1c = {k: {int(c): np.where((v['b'] * 4 + np.log2(v['r'])) == c)[0] for c in range(0, 16, 4)} for k, v in sets.items()}
    for i in range(B):
        pick1 = rng.integers(0, 4, 4)          # 공유 r=1 셀(예산 4개) 재표집
        phis = {}
        for k in ('base', 'trunc', 'hc'):
            keys = list(cl[k].keys()); pk = rng.integers(0, len(keys), len(keys))
            idx = np.concatenate([cl[k][keys[j]] for j in pk] + [r1c[k][int(4 * b)] for b in pick1])
            th, _ = fit_phi(sub(sets[k], idx), nstart=3, x0=fits[k], seed=i); phis[k] = th[5]
        p_b.append(phis['base']); p_tr.append(phis['trunc']); p_hc.append(phis['hc'])
        d_tr.append(phis['trunc'] - phis['base']); d_hc.append(phis['hc'] - phis['base'])
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out['bootstrap'] = dict(B=B, phi_base_ci=q(p_b), phi_trunc_ci=q(p_tr), phi_hc_ci=q(p_hc), dphi_trunc=dict(hat=float(fits['trunc'][5] - fits['base'][5]), ci95=q(d_tr), frac_ge0=float(np.mean(np.array(d_tr) >= 0))),
                            dphi_hc=dict(hat=float(fits['hc'][5] - fits['base'][5]), ci95=q(d_hc), frac_le0=float(np.mean(np.array(d_hc) <= 0))))
    out['samples'] = dict(phi_base=[float(x) for x in p_b], phi_trunc=[float(x) for x in p_tr], phi_hc=[float(x) for x in p_hc], d_trunc=[float(x) for x in d_tr], d_hc=[float(x) for x in d_hc])
    json.dump(out, open(os.path.join(here, 'case_studies_results.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'samples'}, indent=1)[:600])
