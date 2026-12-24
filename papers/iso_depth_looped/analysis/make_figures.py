"""우리가 그린 그래프 네 장 -> report/figures/own_*.png (matplotlib). 입력: analysis/*_results.json, .scratch 불필요."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
FIG = os.path.join(here, '..', 'report', 'figures'); os.makedirs(FIG, exist_ok=True)
for name in ('Noto Sans CJK KR', 'Apple SD Gothic Neo', 'AppleGothic'):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = name; break
plt.rcParams['axes.unicode_minus'] = False
J = lambda f: json.load(open(os.path.join(here, f)))
R = J('refit_joint_results.json')['formula']; Bt = J('bootstrap_phi_results.json'); Cs = J('case_studies_results.json'); Ck = J('checks_results.json')

# 1) phi 프로파일과 부트스트랩 분포
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
pr = Bt['huber_profile']
ax[0].plot([p['phi'] for p in pr], [p['huber_obj'] * 1e4 for p in pr], 'o-', color='#1f5fae')
ax[0].axvline(0.459, color='#c0392b', ls='--', lw=1); ax[0].text(0.462, ax[0].get_ylim()[1] * 0.97, '논문 0.459', color='#c0392b', fontsize=8, va='top')
ax[0].set_xlabel('φ 고정값 (나머지 모수는 다시 최적화)'); ax[0].set_ylabel('Huber 목적함수 (×1e-4)'); ax[0].set_title('φ 프로파일 (우리 재적합 최소 0.433)', fontsize=10)
ax[1].hist(Bt['cell_block_samples'], bins=20, color='#9db7d9', edgecolor='white')
ci = Bt['cell_block_bootstrap']['ci95']
ax[1].axvspan(ci[0], ci[1], color='#1f5fae', alpha=0.12, label=f'우리 95% [{ci[0]:.2f}, {ci[1]:.2f}]')
ax[1].axvline(0.459, color='#c0392b', ls='--', lw=1, label='논문 점추정 0.459, 구간 [0.41, 0.53]')
ax[1].axvline(Bt['phi_hat'], color='#1f5fae', lw=1.5, label='우리 점추정 0.433')
ax[1].set_xlabel('φ (셀 블록 부트스트랩 200회)'); ax[1].set_ylabel('횟수'); ax[1].legend(fontsize=7.5, loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_phi_profile_bootstrap.png'), dpi=160); plt.close(fig)

# 2) 함수 꼴 비교
names = ['power (논문 식 3)', 'log: No+(1+c ln r)Nr', 'linear: No+(1+c(r-1))Nr', 'saturating: No+(1+g(1-1/r))Nr', 'free g2,g4,g8', 'phi=0 고정', 'phi=1 고정']
lab = ['거듭제곱\n(논문, 1모수)', '로그\n(1모수)', '선형\n(1모수)', '포화\n(1모수)', '자유 g_r\n(3모수)', 'φ=0', 'φ=1']
ins = [R[n]['rmse_nats'] for n in names]; ext = [R['extrapolate_to_b5'][n]['rmse'] for n in names]
fig, ax = plt.subplots(figsize=(8.6, 3.6)); x = np.arange(len(names)); w = 0.38
ax.bar(x - w / 2, ins, w, label='표본 안 RMSE (116점)', color='#1f5fae'); ax.bar(x + w / 2, ext, w, label='외삽 RMSE (5개 예산으로 적합, 2.15e19 예측)', color='#e08a2c')
ax.axhline(R['per-arch Chinchilla (20모수)']['rmse_nats'], color='gray', ls=':', lw=1); ax.text(2.0, R['per-arch Chinchilla (20모수)']['rmse_nats'] - 0.0016, '점선: 아키텍처별 Chinchilla 20모수 RMSE', fontsize=7.5, ha='left', color='dimgray')
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel('RMSE (nats)'); ax.legend(fontsize=8, loc='upper left'); ax.set_title('r에 대한 함수 꼴 비교 (공개 점 재적합)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_forms.png'), dpi=160); plt.close(fig)

# 3) 사례 연구 Delta phi 부트스트랩
S = Cs['samples']; b = Cs['bootstrap']
fig, ax = plt.subplots(figsize=(7.6, 3.3))
rows = [('truncated BPTT', Cs['trunc']['phi'] - Cs['base']['phi'], b['dphi_trunc']['ci95'], -0.073), ('hyperconnections', Cs['hc']['phi'] - Cs['base']['phi'], b['dphi_hc']['ci95'], 0.193)]
for i, (n, h, ci, pap) in enumerate(rows):
    ax.plot(ci, [i, i], color='#1f5fae', lw=4, alpha=0.5, solid_capstyle='butt'); ax.plot([h], [i], 'o', color='#1f5fae', label='우리 점추정과 95% 구간' if i == 0 else None)
    ax.plot([pap], [i + 0.18], 'D', color='#c0392b', label='논문 표 3 (0.380-0.453, 0.646-0.453)' if i == 0 else None)
ax.axvline(0, color='k', lw=0.8); ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel('Δφ = φ(변형) - φ(기준선, 하위 4개 예산)'); ax.legend(fontsize=8, loc='lower right'); ax.set_ylim(-0.5, 1.6)
ax.set_title('Δφ 구간 (셀 블록 부트스트랩 120회, r=1 셀 공유)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_case_dphi.png'), dpi=160); plt.close(fig)

# 4) 프런티어 간격: 격자(포물선)와 적합 법칙의 외삽
fig, ax = plt.subplots(figsize=(7.6, 3.8))
Cb = [4.64e17, 1e18, 2.15e18, 4.64e18, 1e19, 2.15e19]
for r, c in ((2, '#2ca02c'), (4, '#ff7f0e'), (8, '#d62728')):
    ax.plot(Cb, Ck['frontier_gap'][str(r)]['by_budget'], 'o', color=c)
    Cs_ = [4.64e17, 2.15e19, 1e21, 1e22]; ax.plot(Cs_, [Ck['law_optimum'][f'{C:.3g}']['gap'][str(r)] for C in Cs_], '--', color=c, label=f'r={r} 적합 법칙(점선, 외삽)')
ax.scatter([4e20], [0.061], marker='*', s=130, color='k', zorder=5, label='논문 s=34 실행 r=4 (0.061, 최적점 아님)')
ax.set_xscale('log'); ax.set_xlabel('학습 계산량 C (FLOPs)'); ax.set_ylabel('r=1 대비 계산 최적 손실 간격 (nats)'); ax.legend(fontsize=7.5); ax.set_title('간격: 격자 점은 그림 3 포물선 최솟값, 점선은 적합 법칙', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'own_frontier_gap.png'), dpi=160); plt.close(fig)
print('ok')
