"""공개 점 116개(그림 3)로 식 3의 결합 법칙을 다시 적합하고 함수 꼴을 비교한다. 결과: refit_joint_results.json
실행: tools/memguard.sh 1024 python3 -I analysis/refit_joint.py formula  (그다음 t7. 각각 약 1.5분, BLAS 1스레드)"""
import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lawlib as L

here = os.path.dirname(os.path.abspath(__file__))
OUT = {}

FORMS = {
    'power (논문 식 3)': (L.power, 1, [(-3, 3)]),
    'phi=0 고정': (lambda p, No, Nr, r: No + Nr * r ** 0.0, 0, []),
    'phi=1 고정': (lambda p, No, Nr, r: No + Nr * r ** 1.0, 0, []),
    'log: No+(1+c ln r)Nr': (lambda p, No, Nr, r: No + (1 + p[0] * np.log(r)) * Nr, 1, [(0, 10)]),
    'linear: No+(1+c(r-1))Nr': (lambda p, No, Nr, r: No + (1 + p[0] * (r - 1)) * Nr, 1, [(0, 3)]),
    'saturating: No+(1+g(1-1/r))Nr': (lambda p, No, Nr, r: No + (1 + p[0] * (1 - 1 / r)) * Nr, 1, [(0, 30)]),
    'free g2,g4,g8': (lambda p, No, Nr, r: No + np.where(r == 1, 1.0, np.where(r == 2, p[0], np.where(r == 4, p[1], p[2]))) * Nr, 3, [(0.01, 8)] * 3),
}

def run_form(name, X, nstart=40, seed=0):
    form, k, box = FORMS[name]
    th, f, pred, Xs, y = L.fit(form, X, k, box, nstart=nstart, seed=seed)
    s = L.summarize(th, pred, Xs, y, X)
    n = len(y); sse = float(np.sum((X['L'] - np.exp(pred(th, Xs))) ** 2))
    kk = 5 + k
    s.update(th=[float(t) for t in th], huber=float(f), k=kk, n=n,
             aic_gauss=float(n * math.log(sse / n) + 2 * kk), aicc=float(n * math.log(sse / n) + 2 * kk + 2 * kk * (kk + 1) / (n - kk - 1)))
    return th, pred, Xs, y, s

def predict(th, pred, X, nm=1e6):
    Xs = dict(X); Xs['No'] = X['No'] / nm; Xs['Nr'] = X['Nr'] / nm; Xs['D'] = X['D'] / 1e9
    return np.exp(pred(th, Xs))

def sub(X, m):
    return {k: v[m] for k, v in X.items()}

if __name__ == '__main__':
    path = os.path.join(here, 'refit_joint_results.json')
    if os.path.exists(path): OUT.update(json.load(open(path)))
    for dmode in (sys.argv[1:] or ['formula', 't7']):
        X = L.arr(L.load_main(dmode)); res = {}
        # 1) 함수 꼴 비교
        fits = {}
        for name in FORMS:
            th, pred, Xs, y, s = run_form(name, X)
            fits[name] = (th, pred); res[name] = s
        # 자유 g_r에서 암시되는 phi_r
        g = res['free g2,g4,g8']['th'][5:]
        res['free g2,g4,g8']['implied_phi_r'] = {str(r): math.log(gr) / math.log(r) for r, gr in zip((2, 4, 8), g)}
        # 아키텍처별 Chinchilla (20모수) 기준
        sse = 0.0; per = {}
        for r in (1, 2, 4, 8):
            m = X['r'] == r; Xr = sub(X, m); Xr['No'] = Xr['N']; Xr['Nr'] = np.zeros_like(Xr['N'])
            th, f, pred, Xs, y = L.fit(lambda p, No, Nr, rr: No + 0 * Nr, Xr, 0, [], nstart=40)
            rl = Xr['L'] - np.exp(pred(th, Xs)); sse += float(np.sum(rl ** 2)); per[str(r)] = dict(th=[float(t) for t in th], rmse=float(np.sqrt(np.mean(rl ** 2))), alpha=float(th[1]), beta=float(th[3]), E=float(math.exp(th[4])))
        n = 116; res['per-arch Chinchilla (20모수)'] = dict(rmse_nats=math.sqrt(sse / n), k=20, n=n, aic_gauss=n * math.log(sse / n) + 40, per_arch=per)
        # 2) phi 프로파일 (phi를 고정하고 나머지 최적화)
        prof = []
        for ph in np.round(np.arange(0, 1.0001, 0.05), 2):
            th, f, pred, Xs, y = L.fit(lambda p, No, Nr, r, ph=ph: No + Nr * r ** ph, X, 0, [], nstart=15)
            rl = X['L'] - np.exp(pred(th, Xs)); prof.append(dict(phi=float(ph), sse=float(np.sum(rl ** 2)), rmse=float(np.sqrt(np.mean(rl ** 2))), alpha=float(th[1]), beta=float(th[3])))
        res['profile'] = prof
        # 3) 예산 절반 (논문 G.3: C<=2.15e18, C>=4.64e18)
        for nm_, m in (('low half (b<=2)', X['b'] <= 2), ('high half (b>=3)', X['b'] >= 3), ('4 lower budgets (b<=3)', X['b'] <= 3)):
            th, pred, Xs, y, s = run_form('power (논문 식 3)', sub(X, m)); res['half ' + nm_] = dict(n=int(m.sum()), phi=s['th'][5], alpha=s['th'][1], beta=s['th'][3], r2=s['r2'], rmse=s['rmse_nats'])
        # 4) 외삽: b=0..4로 적합, b=5(2.15e19) 예측
        ext = {}
        mtr = X['b'] <= 4; mte = X['b'] == 5
        for name in FORMS:
            if name.startswith('phi='): pass
            th, pred, Xs, y, s = run_form(name, sub(X, mtr), nstart=30)
            Xt = sub(X, mte); pr = predict(th, pred, Xt); err = pr - Xt['L']
            ext[name] = dict(phi_or_shape=s['th'][5:], rmse=float(np.sqrt(np.mean(err ** 2))), bias=float(err.mean()), maxabs=float(np.abs(err).max()),
                             gap_err_by_r={str(r): float(err[Xt['r'] == r].mean()) for r in (1, 2, 4, 8)})
        res['extrapolate_to_b5'] = ext
        # 5) 예산별 이탈(leave-one-budget-out) 교차검증
        lobo = {}
        for name in ('power (논문 식 3)', 'log: No+(1+c ln r)Nr', 'linear: No+(1+c(r-1))Nr', 'saturating: No+(1+g(1-1/r))Nr', 'free g2,g4,g8'):
            se = []; phis = []
            for b in range(6):
                th, pred, Xs, y, s = run_form(name, sub(X, X['b'] != b), nstart=20)
                Xt = sub(X, X['b'] == b); e = predict(th, pred, Xt) - Xt['L']; se += list(e ** 2)
                if name.startswith('power'): phis.append(s['th'][5])
            lobo[name] = dict(cv_rmse=float(np.sqrt(np.mean(se))))
            if phis: lobo[name]['phi_by_left_out_budget'] = [float(p) for p in phis]
        res['leave_one_budget_out'] = lobo
        # 6) 큰 규모 외삽 실행 (s=34, r=1과 r=4, 47B 토큰; 표 12: 2.047, 2.108)
        th, pred = fits['power (논문 식 3)']
        ex = {}
        for r, Lobs in ((1, 2.047), (4, 2.108)):
            no, nr = L.counts(34, r)
            Xe = dict(No=np.array([no]), Nr=np.array([nr]), r=np.array([float(r)]), D=np.array([47e9]))
            ex[str(r)] = dict(pred=float(predict(th, pred, Xe)[0]), obs=Lobs)
        ex['gap_pred'] = ex['4']['pred'] - ex['1']['pred']; ex['gap_obs'] = 0.061
        res['s34_47B'] = ex
        # 7) 공선성
        Ne = np.log(L.power([0.0], X['No'], X['Nr'], X['r']) if False else X['No'] + X['r'] ** res['power (논문 식 3)']['th'][5] * X['Nr'])
        lD = np.log(X['D']); lC = np.log(X['C'])
        A = np.column_stack([np.ones(116), Ne, lC]); coef, *_ = np.linalg.lstsq(A, lD, rcond=None)
        r2 = 1 - np.sum((lD - A @ coef) ** 2) / np.sum((lD - lD.mean()) ** 2)
        within = []
        for b in range(6):
            m = X['b'] == b; within.append(float(np.corrcoef(Ne[m], lD[m])[0, 1]))
        res['collinearity'] = dict(corr_logNeff_logD_all=float(np.corrcoef(Ne, lD)[0, 1]), R2_logD_on_logNeff_logC=float(r2), corr_within_budget=within,
                                   n_cells=24, runs_per_cell=[int(np.sum((X['b'] == b) & (X['r'] == r))) for b in range(6) for r in (1, 2, 4, 8)])
        OUT[dmode] = res
    json.dump(OUT, open(path, 'w'), indent=1, ensure_ascii=False)
    for dm in OUT:
        print('==', dm)
        for k, v in OUT[dm].items():
            if isinstance(v, dict) and 'rmse_nats' in v:
                print('%-34s rmse %.5f  aic %.1f  th_shape %s' % (k, v['rmse_nats'], v.get('aic_gauss', float('nan')), np.round(v.get('th', [])[5:], 3) if 'th' in v else ''))
