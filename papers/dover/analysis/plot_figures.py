"""그래프 세 장(matplotlib). 입력은 recompute_results.json, table7_results.json.

  report/figures/own_outcomes.png        표 3 검증 결과 구성(데이터셋별)
  report/figures/own_null_reference.png  표 2 성공률(Wilson)과 개입 없는 재실행 참고값
  report/figures/own_table7.png          표 7 재계산: 라벨 불확실 대 확실 사례의 단계 정확도
실행: python3 -I analysis/plot_figures.py
"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, 'report', 'figures'); os.makedirs(FIG, exist_ok=True)
for name in ('Noto Sans CJK KR', 'Noto Sans KR', 'Apple SD Gothic Neo', 'AppleGothic', 'NanumGothic'):
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams['font.family'] = name; break
plt.rcParams['axes.unicode_minus'] = False
BLUE, ORANGE, GREY, GREEN, RED = '#1f5fae', '#c4561a', '#8a8a85', '#2a7d4f', '#a33a3a'
rec = json.load(open(os.path.join(HERE, 'recompute_results.json')))
t7 = json.load(open(os.path.join(HERE, 'table7_results.json')))

# 1. 표 3 구성
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ds = ['WW-AB', 'WW-GAIA', 'GAIA-L1']
cats = [('V', 'Validated', GREEN), ('P', 'Partially', '#9cc3a8'), ('R', 'Refuted', RED), ('I', 'Inconclusive', GREY)]
left = [0, 0, 0]
for key, lab, col in cats:
    vals = [rec['table3'][d]['shares'][key] * 100 for d in ds]
    ax.barh(ds, vals, left=left, color=col, label=lab, height=0.55)
    for i, v in enumerate(vals):
        if v > 5: ax.text(left[i] + v / 2, i, f'{v:.0f}', ha='center', va='center', color='white', fontsize=8)
    left = [l + v for l, v in zip(left, vals)]
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('시도 비율 (%)')
ax.set_title('표 3 재계산: 개입 뒤 가설 판정 (n = 72, 99, 63)', fontsize=10)
ax.legend(ncol=4, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.22), frameon=False)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_outcomes.png'), dpi=160); plt.close(fig)

# 2. 성공률과 참고값
fig, ax = plt.subplots(figsize=(6.4, 3.4))
tsr = {'WW-AB': 17.6, 'WW-GAIA': 17.6, 'GAIA-L1': 27.5}
w = rec['tsr_wilson_runs']
for i, d in enumerate(ds):
    lo, hi = [x * 100 for x in w[d]]
    ax.errorbar(i, tsr[d], yerr=[[tsr[d] - lo], [hi - tsr[d]]], fmt='o', color=BLUE, capsize=4)
    ax.text(i + 0.08, tsr[d], f'{tsr[d]}', va='center', fontsize=8, color=BLUE)
n = rec['null_rerun_reference']
ax.axhspan(n['wilson'][0] * 100, n['wilson'][1] * 100, xmin=0.02, xmax=0.70, color=ORANGE, alpha=0.18)
ax.hlines(n['rate'] * 100, -0.4, 1.5, color=ORANGE, lw=1.5)
ax.text(-0.38, n['rate'] * 100 + 1.2, '개입 없는 재실행(WW 57건 중 5건, 8.8%, 95% 3.8–19)', color=ORANGE, fontsize=7.5)
sens = rec['gaia_l1_null_sensitivity']['E[p|failed first run] by kappa']
ax.vlines(2.35, sens['0.5'] * 100, sens['1000000000.0'] * 100, color=ORANGE, lw=6, alpha=0.35)
ax.text(2.42, 30, '개입 없는 재실행의 가능 범위\n(14–42%, 사례 난이도\n이질성에 따라)', color=ORANGE, fontsize=7.2, va='center')
ax.set_xticks(range(3)); ax.set_xticklabels(ds); ax.set_xlim(-0.5, 3.4); ax.set_ylim(0, 45)
ax.set_ylabel('시도 성공률 (%)'); ax.set_title('표 2 성공률(3회 실행 합산 Wilson 구간)과 개입 없는 재실행 참고값', fontsize=9.5)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_null_reference.png'), dpi=160); plt.close(fig)

# 3. 표 7
fig, ax = plt.subplots(figsize=(6.0, 3.2))
bars = [('불확실 14건', 'uncertain'), ('확실 15건', 'certain')]
xs = 0
for gi, (lab, key) in enumerate(bars):
    for mi, (m, col) in enumerate((('gpt4o', BLUE), ('gpt5', ORANGE))):
        r = t7[f'{key}_{m}']; x = gi * 3 + mi
        a = r['acc'] * 100; lo, hi = [v * 100 for v in r['cluster_boot95']]
        ax.bar(x, a, color=col, width=0.8, label=('GPT-4o' if m == 'gpt4o' else 'GPT-5') if gi == 0 else None)
        ax.errorbar(x, a, yerr=[[a - lo], [hi - a]], color='black', capsize=3, lw=1)
        ax.text(x, hi + 2, f"{r['k']}/{r['n_runs']}", ha='center', fontsize=7.5)
ax.set_xticks([0.5, 3.5]); ax.set_xticklabels([b[0] for b in bars])
ax.set_ylabel('단계 정확도 (%)'); ax.set_ylim(0, 100)
ax.set_title('표 7 재계산: 라벨 불확실 여부별 단계 정확도 (사례 단위 부트스트랩 95%)', fontsize=9.2)
ax.legend(frameon=False, fontsize=8)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_table7.png'), dpi=160); plt.close(fig)
print('ok')
