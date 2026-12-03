"""그래프 세 장을 그린다(matplotlib). 입력은 release_stats_results.json과 recompute_results.json.

  report/figures/own_baselines.png     표 4 모델 범위 대 단순 기준선(text·video)
  report/figures/own_release_counts.png 공개 릴리스 개수 대 논문 12,326
  report/figures/own_protocol_step.png  표 5의 단계 정확도(프로토콜별)와 95% 구간
실행: python3 -I analysis/plot_figures.py
"""
import json, os, math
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

rel = json.load(open(os.path.join(HERE, 'release_stats_results.json')))
rec = json.load(open(os.path.join(HERE, 'recompute_results.json')))
BLUE, ORANGE, GREY, GREEN = '#1f5fae', '#c4561a', '#8a8a85', '#2a7d4f'

# ---- 1. 모델 범위 대 기준선 ----
cmp = rec['table4']['vs_simple_baselines']
panels = [('text.Agent', 'text: Agent', 'baseline_majority_agent_macro', '최빈 에이전트(프레임워크 평균)'),
          ('text.Step', 'text: Step', 'baseline_modal_step_macro', '최빈 단계(프레임워크 평균)'),
          ('text.Error', 'text: Error(macro-F1)', 'baseline_framework_majority_macroF1', '프레임워크별 최빈 모드'),
          ('video.Agent', 'video: Agent', 'baseline_majority_agent', '항상 orchestrator'),
          ('video.Step', 'video: Step', 'baseline_last_step_macro', '항상 마지막 단계(DVD·EVA 평균)'),
          ('video.Error', 'video: Error(macro-F1)', 'baseline_framework_majority_macroF1', '프레임워크별 최빈 모드')]
fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2))
for ax, (key, title, bkey, blabel) in zip(axes.flat, panels):
    c = cmp[key]; lo, hi, b = c['models_min'], c['models_max'], c[bkey]
    ax.barh([0], [hi - lo], left=lo, color=BLUE, alpha=.85, height=.5)
    ax.axvline(b, color=ORANGE, lw=2)
    ax.text(lo, .42, f'{lo:.1f}', ha='right', fontsize=8, color=BLUE); ax.text(hi, .42, f'{hi:.1f}', ha='left', fontsize=8, color=BLUE)
    ax.text(b, -.5, f' 기준선 {b:.1f}', ha='left' if b < (lo + hi) / 2 else 'right', fontsize=8, color=ORANGE, bbox=dict(fc='white', ec='none', pad=1))
    ax.set_yticks([]); ax.set_ylim(-.8, .8); ax.set_title(title, fontsize=10)
    ax.set_xlim(max(0, min(lo, b) - 12), max(hi, b) + 12)
    ax.set_xlabel(blabel, fontsize=8, color=ORANGE)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
fig.suptitle('표 4의 모델 범위(파랑, 7~10개 모델)와 공개 분할의 단순 기준선(주황)', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_baselines.png'), dpi=160); plt.close(fig)

# ---- 2. 개수 ----
c = rel['counts']
fig, ax = plt.subplots(figsize=(6.4, 3.6))
mods = ['text', 'image(+gui)', 'video']
rel_n = [c['release_by_modality'][m] for m in mods]
imp = [c['implied_paper_n_from_fig3'][k] for k in ('text', 'image', 'video')]
x = range(3); w = .36
ax.bar([i - w / 2 for i in x], imp, w, color=GREY, label='논문 그림 3에서 환산(12,326 x 비율)')
ax.bar([i + w / 2 for i in x], rel_n, w, color=BLUE, label='공개 릴리스(HF)')
for i, (a, b) in enumerate(zip(imp, rel_n)):
    ax.text(i - w / 2, a + 80, str(a), ha='center', fontsize=8); ax.text(i + w / 2, b + 80, str(b), ha='center', fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(['text', 'image(+GUI)', 'video']); ax.set_ylabel('궤적 수')
ax.legend(fontsize=8, frameon=False); ax.set_title(f"공개 릴리스 {c['release_total']:,}건 대 논문 {c['paper_total']:,}건", fontsize=10)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_release_counts.png'), dpi=160); plt.close(fig)

# ---- 3. 프로토콜별 단계 정확도 (표 5) ----
M5 = {'GPT-5.4': (65.5, 55.8, 62.8), 'Claude S4.6': (64.1, 54.1, 57.7), 'Gemini 3 Flash': (63.9, 54.0, 59.7), 'Grok 4.1': (57.9, 56.2, 54.2),
      'gpt-oss-120b': (62.6, 51.8, 54.7), 'GLM-5': (67.4, 63.0, 63.6), 'DeepSeek-V4': (66.2, 62.3, 47.1), 'Gemma 4': (59.7, 51.4, 58.9),
      'Llama-4 Mav.': (61.0, 51.1, 53.1), 'Qwen3.5': (63.5, 56.1, 59.0)}
se = rec['table5']['se_step_pp_at_60']
fig, ax = plt.subplots(figsize=(7.2, 4.2))
cols = [BLUE, ORANGE, GREEN]; labs = ['all-at-once', 'step-by-step', 'binary search']
for j in range(3):
    ys = [list(M5.values())[i][j] for i in range(10)]
    ax.errorbar(range(10), ys, yerr=1.96 * se, fmt='o', color=cols[j], label=labs[j], capsize=2, alpha=.9, ms=4,
                elinewidth=1, xerr=None)
ax.set_xticks(range(10)); ax.set_xticklabels(list(M5), rotation=40, ha='right', fontsize=8)
ax.set_ylabel('Step 정확도(%)'); ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.28))
ax.set_title(f'표 5 단계 정확도. 막대는 가정한 +-{1.96 * se:.1f}%p(1,444건 소집합, 모달리티 평균)', fontsize=10)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_protocol_step.png'), dpi=160); plt.close(fig)
print('ok')
