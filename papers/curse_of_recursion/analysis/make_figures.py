"""우리가 그린 그래프 4장 (논문 그림은 쓰지 않는다). 입력은 analysis/*.json. 사용: python3 -I make_figures.py <analysis 폴더> <출력 폴더>"""
import sys, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import digamma, polygamma
from scipy.stats import norm
for f in ('AppleSDGothicNeo', 'Apple SD Gothic Neo', 'Noto Sans CJK KR', 'NanumGothic'):
    try:
        from matplotlib import font_manager as fm
        if any(f.lower().replace(' ', '') in x.name.lower().replace(' ', '') for x in fm.fontManager.ttflist):
            plt.rcParams['font.family'] = [x.name for x in fm.fontManager.ttflist if f.lower().replace(' ', '') in x.name.lower().replace(' ', '')][0]; break
    except Exception: pass
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'cm'
A, O = sys.argv[1], sys.argv[2]
th = json.load(open(f'{A}/theory_check_results.json')); rf = json.load(open(f'{A}/recompute_figs_results.json'))

# 1. 식 4, 5 대 정확값
rows = th['A']['rows']
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for M in (30, 100, 1000):
    r = [x for x in rows if x['M'] == M]
    ax[0].plot([x['N'] for x in r], [x['ratio_eq4_v3'] for x in r], 'o-', label=f'v3 식 4, M={M}')
    ax[0].plot([x['N'] for x in r], [x['ratio_eq4_v1'] for x in r], 'x--', color=ax[0].lines[-1].get_color(), alpha=.5)
    ax[1].plot([x['N'] for x in r], [x['ratio_eq5'] for x in r], 'o-', label=f'M={M}')
ax[0].axhline(1, color='k', lw=.6); ax[0].set_xscale('log'); ax[0].set_title('식 4 / 정확값 (점선 x: v1 식 4)'); ax[0].set_xlabel('적합 횟수 N'); ax[0].legend(fontsize=7)
ax[1].axhline(1, color='k', lw=.6); ax[1].set_xscale('log'); ax[1].set_title('식 5 / 정확한 분산'); ax[1].set_xlabel('적합 횟수 N'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{O}/fig1_eq_check.png', dpi=150); plt.close()

# 2. 위험의 평균 부분과 sigma 부분, 중앙값 sigma
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for M in (100, 1000):
    N = np.unique(np.logspace(0, 4, 40).astype(int)); c = [x for x in range(1)]
    from math import gamma, lgamma
    nu = M - 1; lc = 0.5 * math.log(2 / nu) + lgamma(M / 2) - lgamma(nu / 2)
    ax[0].plot(N, N / M, '--', label=f'평균 부분 N/M (M={M})')
    ax[0].plot(N, 2 * (1 - np.exp(N * lc)), label=f'sigma 부분 (M={M})')
    mu = float(digamma(nu / 2) + math.log(2 / nu)); v = float(polygamma(1, nu / 2))
    n = np.logspace(0, 4, 60)
    ax[1].plot(n, np.exp(n * mu / 2), label=f'중앙값 M={M}')
    ax[1].fill_between(n, np.exp(n * mu / 2 + norm.ppf(.05) * np.sqrt(n * v / 4)), np.exp(n * mu / 2 + norm.ppf(.95) * np.sqrt(n * v / 4)), alpha=.2)
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_title('E[R_W2] / sigma^2 의 두 부분 (정확식)'); ax[0].set_xlabel('세대 수 N'); ax[0].legend(fontsize=7)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_ylim(1e-4, 3); ax[1].set_title('sigma_n 중앙값과 5~95% (비편향 분산)'); ax[1].set_xlabel('세대 n'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{O}/fig2_gaussian_exact.png', dpi=150); plt.close()

# 3. 그림 10 다시 읽은 값
pts = json.load(open(f'{A}/fig10_points.json'))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for a, p, t in zip(ax, 'ab', ('원본 0%, 5에폭', '원본 10%, 10에폭')):
    for r in pts[p]['runs']: a.plot(range(10), r['mean'], '-', alpha=.4)
    a.plot(range(10), rf['fig10'][p]['mean_by_gen'], 'k-o', label='5실행 평균')
    a.set_title(t); a.set_xlabel('세대 (0=Real)'); a.set_ylabel('wikitext2 test 퍼플렉시티'); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{O}/fig3_fig10_reread.png', dpi=150); plt.close()

# 4. 그림 11 분위수
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for a, p, t in zip(ax, 'ab', ('원본 0%', '원본 10%')):
    g = rf['fig11'][p]; ks = sorted(g, key=int)
    a.plot([int(k) for k in ks], [g[k]['median'] for k in ks], 'o-', label='중앙값')
    a.plot([int(k) for k in ks], [g[k]['p90'] for k in ks], 's-', label='90%')
    a.plot([int(k) for k in ks], [g[k]['p99'] for k in ks], '^-', label='99%')
    a.plot([int(k) for k in ks], [g[k]['p10'] for k in ks], 'v-', label='10%')
    a.set_yscale('log'); a.set_title(f'생성 문장 퍼플렉시티 분위수 ({t})'); a.set_xlabel('생성한 세대'); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{O}/fig4_fig11_quantiles.png', dpi=150); plt.close()
