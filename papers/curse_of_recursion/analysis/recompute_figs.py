"""그림 10(세대별 퍼플렉시티, 실행 5개)과 그림 11(문장 퍼플렉시티 히스토그램)에서 읽은 값을 다시 계산하고 검정한다.
입력: fig10_points.json, fig11_hist.json (extract_fig10.py, extract_fig11.py의 출력).
사용: python3 -I recompute_figs.py <fig10.json> <fig11.json> <out.json>
검정은 모두 실행 5개(n=5) 위의 것이다. 시드가 5개라 검정력이 낮고, 세대 0('Real')은 5개 실행이 같은 체크포인트를 공유한다.
"""
import sys, json
import numpy as np
from scipy import stats

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj.tolist()

def fig10(path):
    d = json.load(open(path)); out = {}
    for panel, name in (('a', '5에폭, 원본 0%'), ('b', '10에폭, 원본 10% 보존')):
        runs = np.array([r['mean'] for r in d[panel]['runs']])    # 5 x 10 (Real,1..9)
        sds = np.array([[(h - l) / 2 for h, l in zip(r['hi'], r['lo'])] for r in d[panel]['runs']])
        gen = np.arange(10)
        res = {'setting': name, 'mean_by_gen': runs.mean(0).tolist(), 'sd_across_runs_by_gen': runs.std(0, ddof=1).tolist(),
               'band_halfwidth_range': [float(sds.min()), float(sds.max())], 'real_value': float(runs[:, 0].mean()),
               'real_sd_across_runs': float(runs[:, 0].std(ddof=1))}
        real = runs[:, 0].mean()
        res['delta_vs_real_min_max_gen1_9'] = [float((runs[:, 1:] - real).min()), float((runs[:, 1:] - real).max())]
        res['delta_vs_real_min_max_gen2_9'] = [float((runs[:, 2:] - real).min()), float((runs[:, 2:] - real).max())]
        res['delta_gen1_mean'] = float(runs[:, 1].mean() - real); res['delta_gen9_mean'] = float(runs[:, 9].mean() - real)
        res['pct_gen9_over_real'] = float(100 * (runs[:, 9].mean() / real - 1))
        tests = {}
        # 1) gen1 대 gen9 (같은 실행 안 쌍체)
        t = stats.ttest_rel(runs[:, 1], runs[:, 9]); tests['gen1_vs_gen9_paired_t'] = {'mean_diff': float((runs[:, 1] - runs[:, 9]).mean()), 't': float(t.statistic), 'p': float(t.pvalue)}
        # 2) gen2..9 기울기 (세대당 퍼플렉시티 변화), 실행별 OLS 후 5개 기울기 t 검정
        for lo in (2, 5):
            sl = np.array([np.polyfit(gen[lo:], r[lo:], 1)[0] for r in runs])
            tt = stats.ttest_1samp(sl, 0.0)
            tests[f'slope_gen{lo}_9_per_gen'] = {'slopes': sl.tolist(), 'mean': float(sl.mean()), 'se': float(sl.std(ddof=1) / np.sqrt(5)), 't': float(tt.statistic), 'p': float(tt.pvalue)}
        # 3) 마지막 세대 대 Real
        t = stats.ttest_rel(runs[:, 9], runs[:, 0]); tests['gen9_vs_real_paired_t'] = {'mean_diff': float((runs[:, 9] - runs[:, 0]).mean()), 't': float(t.statistic), 'p': float(t.pvalue)}
        # 4) 증가 방향 검정: gen k에서 k+1로 (k=1..8) 평균 변화
        steps = []
        for k in range(1, 9):
            df = runs[:, k + 1] - runs[:, k]; tt = stats.ttest_1samp(df, 0.0)
            steps.append({'from': k, 'to': k + 1, 'mean_diff': float(df.mean()), 'p': float(tt.pvalue)})
        hp = holm([s['p'] for s in steps])
        for s, p in zip(steps, hp): s['p_holm'] = p
        tests['stepwise_gen_k_to_k1'] = steps
        res['tests'] = tests
        out[panel] = res
    # 5) 원본 10%+10에폭(b) 대 0%+5에폭(a) : 같은 세대끼리 평균 차이 (교란: 에폭 수도 다름)
    a = np.array([r['mean'] for r in d['a']['runs']]); b = np.array([r['mean'] for r in d['b']['runs']])
    out['b_minus_a_by_gen'] = (b.mean(0) - a.mean(0)).tolist()
    return out

def fig11(path):
    d = json.load(open(path)); out = {}
    for panel in ('a', 'b'):
        res = {}
        for g, L in sorted(d[panel]['gens'].items(), key=lambda kv: int(kv[0])):
            L = np.array(L)
            lo10, hi10, h = L[:, 0], L[:, 1], L[:, 2]
            mid = 10 ** ((lo10 + hi10) / 2)          # 퍼플렉시티
            w = h / h.sum()                          # 막대 하나의 질량 (선형 퍼플렉시티 등간격 구간, density=True 정규화)
            o = np.argsort(mid); mid = mid[o]; w = w[o]; cum = np.cumsum(w)
            q = lambda p: float(mid[np.searchsorted(cum, p)])
            res[g] = {'median': q(.5), 'p10': q(.1), 'p90': q(.9), 'p99': q(.99), 'mean_ppl': float((mid * w).sum()), 'mean_log_ppl': float((np.log(mid) * w).sum()),
                      'mass_below_20': float(w[mid < 20].sum()), 'mass_below_30': float(w[mid < 30].sum()), 'mass_above_50': float(w[mid > 50].sum()),
                      'mass_above_100': float(w[mid > 100].sum()), 'max_ppl_plotted': float(mid.max()), 'n_bars': int(len(w))}
        out[panel] = res
    return out

if __name__ == '__main__':
    out = {'fig10': fig10(sys.argv[1]), 'fig11': fig11(sys.argv[2])}
    json.dump(out, open(sys.argv[3], 'w'), indent=1)
    for p in 'ab':
        r = out['fig10'][p]
        print('FIG10', p, r['setting'], 'real', round(r['real_value'], 2), 'sd(real)', round(r['real_sd_across_runs'], 3))
        print('  mean', [round(v, 2) for v in r['mean_by_gen']]); print('  sd  ', [round(v, 2) for v in r['sd_across_runs_by_gen']])
        print('  band half-width', [round(v, 2) for v in r['band_halfwidth_range']], 'delta gen1-9', [round(v, 1) for v in r['delta_vs_real_min_max_gen1_9']], 'gen2-9', [round(v, 1) for v in r['delta_vs_real_min_max_gen2_9']], 'pct gen9', round(r['pct_gen9_over_real'], 1))
        for k, v in r['tests'].items():
            if k != 'stepwise_gen_k_to_k1': print('  ', k, {kk: (np.round(vv, 4).tolist() if isinstance(vv, (float, list)) else vv) for kk, vv in v.items()})
            else: print('   steps', [(s['from'], round(s['mean_diff'], 2), round(s['p'], 4), round(s['p_holm'], 4)) for s in v])
    print('b-a', [round(v, 2) for v in out['fig10']['b_minus_a_by_gen']])
    for p in 'ab':
        print('FIG11', p)
        for g, r in out['fig11'][p].items(): print('  gen', g, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
