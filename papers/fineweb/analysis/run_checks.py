"""FineWeb (arXiv:2406.17557) 검증 계산. 표 재계산, 통계 검정, 닫힌 식 검산.
입력: data/eval_results.csv (저자 공개 평가 결과), analysis/fig_curves.json (extract_fig_curves.py가 PDF 벡터에서 읽은 곡선),
      data/classifier_confusion.json (공식 분류기 모델 카드의 혼동행렬, 이 스크립트 안에도 상수로 둠)
출력: analysis/results.json
실행: OMP_NUM_THREADS=1 python3 -I analysis/run_checks.py   (저장소 루트가 아니라 논문 폴더에서)
"""
import json, math, os, itertools
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = {}

# ---------------------------------------------------------------- 1. 설정 산술
def setup():
    d, L, I, V, heads = 2048, 24, 8192, 50257, 32
    emb = V * d
    per_layer = 4 * d * d + 3 * d * I + 2 * d
    tied = emb + L * per_layer + d
    untied = tied + emb
    tok_step = 64 * 4 * 4 * 2048
    res = dict(
        params_tied=tied, params_untied=untied, tokens_per_step=tok_step,
        steps_350B=350e9 / tok_step, steps_28B=28e9 / tok_step,
        tokens_per_param_28B=28e9 / tied,
        chinchilla_20x_tokens=20 * tied,
        flops_6ND_28B=6 * tied * 28e9, flops_6ND_350B=6 * tied * 350e9,
    )
    # 80,000 H100 GPU-hour 대비 총 FLOPs 대조: 350B 실행 n350회, 28B 실행 n28회 가정
    peak = 989e12
    def gpuh(flops, mfu): return flops / (peak * mfu) / 3600
    res['gpuh_per_run'] = {f'mfu{int(m*100)}': dict(b28=gpuh(res['flops_6ND_28B'], m), b350=gpuh(res['flops_6ND_350B'], m)) for m in (0.3, 0.4, 0.5)}
    # 논문 그림에서 세어 본 350B 실행 수(그림 3,5,9,10,15 합집합 대략)와 28B 실행 수를 가정해 총 시간을 본다
    for n350, n28 in [(20, 50), (22, 48)]:
        res[f'total_gpuh_n350_{n350}_n28_{n28}'] = {k: n350 * v['b350'] + n28 * v['b28'] for k, v in res['gpuh_per_run'].items()}
    return res
OUT['setup'] = setup()

# ---------------------------------------------------------------- 2. MinHash S-곡선, 그림 14
def scurve(s, r, b): return 1 - (1 - s ** r) ** b
def minhash():
    res = {'fineweb_14x8': {}, 'refinedweb_450x20': {}}
    for s in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
        res['fineweb_14x8'][str(s)] = scurve(s, 8, 14)
        res['refinedweb_450x20'][str(s)] = scurve(s, 20, 450)
    res['threshold_fineweb'] = (1 / 14) ** (1 / 8)
    res['threshold_refinedweb'] = (1 / 450) ** (1 / 20)
    res['hash_count_ratio'] = 9000 / 112
    # 그림 14: 20T 토큰 데이터에 모든 문서가 100번씩 있다고 가정하고 S 토큰 표본을 뽑을 때,
    # 표본에서 문서가 k번 나올 확률 Binomial(100, q), q=S/20T. 토큰 기준 비율 = k P(K=k) / E[K]
    bins = {'1': (1, 1), '2': (2, 2), '3': (3, 3), '4-8': (4, 8), '9-16': (9, 16), '17-32': (17, 32), '33+': (33, 100)}
    fig14 = {}
    for name, S in [('1B', 1e9), ('10B', 1e10), ('100B', 1e11), ('350B', 3.5e11), ('1T', 1e12)]:
        q = S / 20e12
        ks = np.arange(1, 101)
        pk = stats.binom.pmf(ks, 100, q)
        w = ks * pk / (100 * q)
        fig14[name] = {b: float(w[(ks >= lo) & (ks <= hi)].sum()) for b, (lo, hi) in bins.items()}
        fig14[name]['mean_copies_in_sample'] = 100 * q
        fig14[name]['frac_tokens_in_docs_with_2plus_copies'] = float(w[ks >= 2].sum())
    res['fig14_binomial'] = fig14
    # 평균 중복도: 기본 필터 후 36T -> 덤프별 20T -> 전역 4T
    res['avg_multiplicity_20T_over_4T'] = 20 / 4
    res['kept_fraction_global'] = 4 / 36; res['kept_fraction_individual'] = 20 / 36
    return res
OUT['minhash'] = minhash()

# ---------------------------------------------------------------- 3. 공개 평가 CSV
TASKS = ['commonsense_qa', 'hellaswag', 'openbookqa', 'piqa', 'siqa', 'winogrande', 'arc', 'mmlu']
CHANCE = dict(commonsense_qa=.2, hellaswag=.25, openbookqa=.25, piqa=.5, siqa=1/3, winogrande=.5, arc=.25, mmlu=.25)
# 문항 수(lighteval max_samples=1000, 큰 벤치마크는 1000으로 자름). arc는 easy+challenge 각 1000개 평균, mmlu는 57 과목 각 최대 1000.
N_ITEMS = dict(commonsense_qa=1000, hellaswag=1000, openbookqa=500, piqa=1000, siqa=1000, winogrande=1000, arc=2000, mmlu=13508)

# MMLU 57개 과목 시험 문항 수(Hendrycks et al. 2021, 합 14,042). 평가는 과목별 최대 1000개로 자르고 과목 단순평균(우리 확인: 값이 k/n 격자에 없음)
MMLU_SIZES = [100, 135, 152, 100, 265, 144, 100, 100, 100, 173, 102, 100, 235, 114, 145, 378, 126, 100, 310, 203, 100, 165, 198, 193, 390, 270, 238, 151, 545,
              216, 204, 237, 223, 131, 121, 108, 163, 112, 103, 234, 100, 783, 346, 895, 306, 311, 324, 282, 1534, 272, 612, 110, 245, 201, 100, 166, 171]
assert len(MMLU_SIZES) == 57 and sum(MMLU_SIZES) == 14042
MMLU_INV_SUM = sum(1.0 / min(n, 1000) for n in MMLU_SIZES)
def se_task(t, p):
    if t == 'mmlu':   # 과목 단순평균의 표준오차 (과목 안은 독립 베르누이, 과목 간 독립 가정)
        return math.sqrt(p * (1 - p) * MMLU_INV_SUM) / 57
    return math.sqrt(p * (1 - p) / N_ITEMS[t])

def infer_n(vals, cands):
    """값이 정수 비율인지로 문항 수를 확인한다: v*n이 모든 체크포인트에서 정수에 가까운 후보 n."""
    out = {}
    for n in cands:
        err = np.abs(vals * n - np.round(vals * n)).max()
        out[n] = float(err)
    return out

def csv_analysis():
    d = pd.read_csv(os.path.join(ROOT, 'data', 'eval_results.csv'))
    res = {}
    cols = [t + '/acc_norm' for t in TASKS]
    res['agg_reproduced_max_abs_diff'] = float((d[cols].mean(axis=1) - d.agg_score).abs().max())
    res['chance_agg'] = float(np.mean(list(CHANCE.values())))
    # 문항 수 확인
    nchk = {}
    for t in TASKS:
        v = d[t + '/acc_norm'].values
        cands = [500, 1000, 2000] if t != 'mmlu' else [13508, 14042, 14000, 57 * 1000]
        e = infer_n(v, cands)
        nchk[t] = e
    res['n_check_max_abs_fractional_part'] = nchk
    last = d.steps.max()
    f = d[d.steps == last].set_index('runname')
    names = list(f.index)
    res['final_step'] = int(last)
    res['final'] = {n: {t: float(f.loc[n, t + '/acc_norm']) for t in TASKS} | {'agg': float(f.loc[n, 'agg_score'])} for n in names}
    # 이항 표준오차
    se = {}
    for n in names:
        s = {t: se_task(t, f.loc[n, t + '/acc_norm']) for t in TASKS}
        s['agg'] = math.sqrt(sum(v ** 2 for v in s.values())) / 8
        se[n] = s
    res['se_binomial'] = se
    # 쌍별 차이 (비쌍 z, Holm)
    pairs = []
    for a, b in itertools.combinations(names, 2):
        diff = f.loc[a, 'agg_score'] - f.loc[b, 'agg_score']
        sd = math.sqrt(se[a]['agg'] ** 2 + se[b]['agg'] ** 2)
        z = diff / sd; p = 2 * (1 - stats.norm.cdf(abs(z)))
        pairs.append(dict(a=a, b=b, diff=float(diff), se=sd, z=float(z), p=float(p)))
    order = np.argsort([x['p'] for x in pairs]); m = len(pairs); prev = 0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pairs[i]['p']); prev = max(prev, adj); pairs[i]['p_holm'] = float(prev)
    res['pairwise_agg_unpaired'] = pairs
    # 쌍별 차이를 같은 문항 상관 rho로 줄인 최소 검출 차이(MDE, 80% 검정력, 양측 5%)
    se1 = float(np.mean([se[n]['agg'] for n in names]))
    res['mde_agg_vs_rho'] = {str(r): (1.96 + 0.84) * math.sqrt(2 * (1 - r)) * se1 for r in (0, 0.3, 0.5, 0.7, 0.9)}
    res['se_single_agg_mean'] = se1
    # 체크포인트 흔들림: 마지막 20개와 학습 중간(28B 토큰 부근, 스텝 8k-18k) 구간의 2차 다항 적합 잔차
    def jitter(lo, hi, deg=2):
        out = {}
        for n in names:
            g = d[(d.runname == n) & (d.steps >= lo) & (d.steps <= hi)]
            x = (g.steps.values - g.steps.values.mean()) / 1000.0
            y = g.agg_score.values * 100
            c = np.polyfit(x, y, deg); resid = y - np.polyval(c, x)
            dof = max(1, len(y) - (deg + 1))
            out[n] = float(math.sqrt((resid ** 2).sum() / dof))
        out['pooled'] = float(math.sqrt(np.mean([v ** 2 for v in out.values()])))
        return out
    res['jitter_last20_sd_points'] = jitter(last - 19000, last)
    res['jitter_8k_18k_sd_points'] = jitter(8000, 18000)
    res['jitter_80k_100k_sd_points'] = jitter(80000, 100000)
    # 1단계 차분 SD(인접 체크포인트 차이)의 마지막 구간
    # 순위 안정성: 마지막 20 체크포인트에서 FineWeb가 각 데이터셋보다 높은 비율
    pv = d.pivot(index='steps', columns='runname', values='agg_score')
    tail = pv.iloc[-20:]
    res['fineweb_rank_last20'] = {n: float((tail['FineWeb (ours)'] > tail[n]).mean()) for n in names if n != 'FineWeb (ours)'}
    res['rank_final_order'] = list(pv.iloc[-1].sort_values(ascending=False).index)
    res['rank_mean_last20_order'] = list(tail.mean().sort_values(ascending=False).index)
    # 벤치마크별 신호 대 잡음(저자 기준 3: 데이터셋 사이 분리가 잡음보다 큰가)
    snr = {}
    for t in TASKS:
        v = np.array([f.loc[n, t + '/acc_norm'] for n in names])
        s = float(np.mean([se[n][t] for n in names]))
        # 귀무: 모든 데이터셋이 같은 참 정확도일 때 관측 SD는 s. 비율 = (관측 SD/s)
        snr[t] = dict(sd_across_datasets=float(v.std(ddof=1)), se_mean=s, ratio=float(v.std(ddof=1) / s),
                      range=float(v.max() - v.min()), chance=CHANCE[t], mean_minus_chance_in_se=float((v.mean() - CHANCE[t]) / s))
        # Q 검정: sum((v-mean)^2/s_i^2) ~ chi2(k-1)
        w = np.array([1 / se[n][t] ** 2 for n in names]); mu = (w * v).sum() / w.sum()
        Q = float((w * (v - mu) ** 2).sum()); snr[t]['Q'] = Q; snr[t]['p_Q'] = float(1 - stats.chi2.cdf(Q, len(names) - 1))
    res['task_snr'] = snr
    # 단조성: 스텝과의 스피어만 상관(1000 스텝 간격)
    mono = {}
    for t in TASKS + ['agg']:
        col = (t + '/acc_norm') if t != 'agg' else 'agg_score'
        mono[t] = {n: float(stats.spearmanr(d[d.runname == n].steps, d[d.runname == n][col]).statistic) for n in names}
        mono[t]['min'] = min(mono[t].values())
    res['monotonic_spearman'] = mono
    # 곡선 최종 값과 평탄도: 마지막 50k 스텝(약 105B 토큰) 동안 agg 증가량
    res['agg_gain_last_105B'] = {n: float(pv[n].iloc[-1] - pv[n].loc[pv.index.max() - 50000]) for n in names}
    res['agg_at_28B_equiv'] = {n: float(pv[n].loc[13000]) for n in names}   # 13k 스텝 ~ 27.3B 토큰
    res['task_gap_fineweb_minus_refinedweb'] = {t: float(f.loc['FineWeb (ours)', t + '/acc_norm'] - f.loc['RefineWeb', t + '/acc_norm']) for t in TASKS}
    res['task_gap_fineweb_minus_c4'] = {t: float(f.loc['FineWeb (ours)', t + '/acc_norm'] - f.loc['C4', t + '/acc_norm']) for t in TASKS}
    return res
OUT['csv'] = csv_analysis()

# ---------------------------------------------------------------- 4. 그림에서 읽은 곡선
def load_figs():
    raw = json.load(open(os.path.join(HERE, 'fig_curves.json')))
    figs = {}
    def get(page, idx): return [r for r in raw if r['page'] == page and r['frame_idx'] == idx][0]
    spec = {
        'fig1': (4, 1, {'WARC': (0.18, 0.569), 'WET': (0.882, 0.373)}),
        'fig2': (4, 0, {'base_filtering': (0.922, 0.4), 'unfiltered_warc': (0.18, 0.569)}),
        'fig3': (5, 1, {'RefinedWeb': (0.922, 0.4), 'global_minhash': (0.18, 0.569), 'base_filtering': (0.882, 0.373)}),
        'fig4': (5, 0, {'originally_removed': (0.922, 0.4), 'originally_kept': (0.18, 0.569)}),
        'fig5': (6, 0, {'RefinedWeb': (0.922, 0.4), 'individual_minhash': (0.18, 0.569), 'global_minhash': (0.882, 0.373), 'base_filtering': (0.11, 0.655)}),
        'fig6': (6, 1, {'all_filters': (0.922, 0.4), 'C4': (0.18, 0.569), 'all_but_tpunct': (0.882, 0.373), 'tpunct': (0.11, 0.655), 'word_length': (0.655, 0.467), 'curly': (0.714, 0.506), 'baseline': (0.0, 0.627)}),
        'fig7': (6, 2, {'combined': (0.922, 0.4), 'punct': (0.18, 0.569), 'line_dup': (0.882, 0.373), 'short_lines': (0.11, 0.655), 'c4_tpunct': (0.655, 0.467), 'baseline': (0.714, 0.506)}),
        'fig9': (8, 1, {'FineWeb': (0.922, 0.4), 'c4_filters': (0.18, 0.569), 'individual_minhash': (0.882, 0.373), 'base_filtering': (0.11, 0.655)}),
        'fig10': (8, 0, {'FineWeb-Edu': (0.922, 0.4), 'Matrix': (0.18, 0.569), 'Dolma1.7': (0.882, 0.373), 'FineWeb': (0.11, 0.655), 'C4': (0.655, 0.467), 'RefinedWeb': (0.714, 0.506), 'Dolma1.6': (0.0, 0.627), 'CC-100': (0.0, 0.0), 'SlimPajama': (0.894, 0.102)}),
        'fig11': (9, 0, {'FineWeb-Edu': (0.922, 0.4), 'Matrix': (0.18, 0.569), 'FineWeb': (0.882, 0.373)}),
        'fig15': (23, 0, {'individual': (0.922, 0.4), 'url_dedup': (0.18, 0.569), 'line_minwords': (0.882, 0.373), 'global': (0.11, 0.655), 'line_dedup': (0.655, 0.467), '3line': (0.714, 0.506)}),
        'fig17': (27, 0, {'FW-Edu-4': (0.922, 0.4), 'FW-Edu-3': (0.18, 0.569), 'FW-Edu-2': (0.882, 0.373), 'FineWeb': (0.11, 0.655)}),
    }
    for k, (pg, ix, cm) in spec.items():
        fr = get(pg, ix); figs[k] = {}
        for lab, col in cm.items():
            cs = [c for c in fr['curves'] if tuple(c['color'][:2]) == col]
            if cs:
                pts = np.array(max(cs, key=lambda c: len(c['pts']))['pts'])
                figs[k][lab] = pts[np.argsort(pts[:, 0])]
    return figs
FIGS = load_figs()

def at(pts, x):  # 선형 보간
    return float(np.interp(x, pts[:, 0], pts[:, 1]))
def tailmean(pts, lo, hi):
    x = np.linspace(lo, hi, 50); return float(np.mean([at(pts, v) for v in x]))

def figs_analysis():
    res = {}
    csvd = pd.read_csv(os.path.join(ROOT, 'data', 'eval_results.csv'))
    csvd['tok'] = csvd.steps * 2.097152e6 / 1e9
    def csvc(name):
        g = csvd[csvd.runname == name].sort_values('steps'); return np.c_[g.tok.values, g.agg_score.values * 100]
    # 4.0 축 보정: 그림 5의 RefinedWeb 곡선은 라벨이 반올림돼 있어 그림 3(정수 눈금)의 같은 곡선에 맞춰 아핀 보정
    x = np.linspace(40, 340, 40)
    y3 = np.array([at(FIGS['fig3']['RefinedWeb'], v) for v in x]); y5 = np.array([at(FIGS['fig5']['RefinedWeb'], v) for v in x])
    A = np.polyfit(y5, y3, 1); res['fig5_to_fig3_affine'] = [float(A[0]), float(A[1])]
    for fk in ('fig5', 'fig15'):   # 그림 15도 같은 반올림 눈금(48, 46, 45, 44, 42)
        for k in FIGS[fk]: FIGS[fk][k][:, 1] = np.polyval(A, FIGS[fk][k][:, 1])
    # 그림 1, 4: 라벨 반올림 축. 시작점(0 토큰)이 모든 실행에서 같은 초기 모델이므로 CSV의 0스텝 agg(33.08)에 맞춰 평행이동
    for k in ('fig1', 'fig4'):
        first = np.mean([FIGS[k][lab][0, 1] for lab in FIGS[k]])
        sh = 33.08 - first
        res[f'{k}_shift_to_step0'] = float(sh)
        for lab in FIGS[k]: FIGS[k][lab][:, 1] += sh
    # 4.1 같은 실행(RefinedWeb)이 그림마다 다르게 읽히는가
    rw = {'fig3': at(FIGS['fig3']['RefinedWeb'], 350), 'fig5(보정)': at(FIGS['fig5']['RefinedWeb'], 350), 'fig10': at(FIGS['fig10']['RefinedWeb'], 350),
          'csv_final': float(csvc('RefineWeb')[-1, 1]), 'csv_mean_last5k': float(csvd[(csvd.runname == 'RefineWeb') & (csvd.steps >= 163000)].agg_score.mean() * 100)}
    res['refinedweb_final_by_source'] = rw
    # 그림 3, 9, 10 vs CSV 전체 곡선 (350B 실행) 평균 차
    dif = {}
    for nm, fk, lab in [('RefineWeb', 'fig3', 'RefinedWeb'), ('RefineWeb', 'fig10', 'RefinedWeb'), ('C4', 'fig10', 'C4'), ('FineWeb (ours)', 'fig10', 'FineWeb'), ('FineWeb (ours)', 'fig9', 'FineWeb'),
                       ('Dolma', 'fig10', 'Dolma1.6'), ('SlimPajama', 'fig10', 'SlimPajama')]:
        c = csvc(nm); xs = np.linspace(100, 345, 50)
        dif[f'{nm} {fk}-csv'] = float(np.mean([at(FIGS[fk][lab], v) - np.interp(v, c[:, 0], c[:, 1]) for v in xs]))
    res['fig_minus_csv_mean_gap_100_345B'] = dif
    res['fig10_final'] = {k: at(v, 350) for k, v in FIGS['fig10'].items()}
    res['fig9_final'] = {k: at(v, 350) for k, v in FIGS['fig9'].items()}
    # 4.2 중복 제거 주장 (그림 3, 5, 15): 마지막 100B 토큰 평균
    def lastmean(fk, lo=250, hi=350): return {k: tailmean(v, lo, hi) for k, v in FIGS[fk].items()}
    res['fig3_tail250_350'] = lastmean('fig3'); res['fig5_tail250_350'] = lastmean('fig5'); res['fig15_tail250_350'] = lastmean('fig15'); res['fig9_tail250_350'] = lastmean('fig9')
    res['fig10_tail250_350'] = lastmean('fig10')
    res['fig3_final'] = {k: at(v, 350) for k, v in FIGS['fig3'].items()}
    res['fig5_final'] = {k: at(v, 350) for k, v in FIGS['fig5'].items()}
    res['fig15_final'] = {k: at(v, 350) for k, v in FIGS['fig15'].items()}
    res['fig4_final'] = {k: at(v, 28) for k, v in FIGS['fig4'].items()}
    res['fig4_tail20_28'] = {k: tailmean(v, 20, 28) for k, v in FIGS['fig4'].items()}
    # 4.3 28B 절제 곡선(그림 1, 2, 6, 7, 17)의 끝값(28B)과 마지막 8B 평균
    for fk in ('fig1', 'fig2', 'fig6', 'fig7', 'fig17'):
        xmax = min(v[:, 0].max() for v in FIGS[fk].values())
        res[f'{fk}_end'] = {k: at(v, xmax) for k, v in FIGS[fk].items()}
        res[f'{fk}_tail'] = {k: tailmean(v, xmax - 6, xmax) for k, v in FIGS[fk].items()}
        res[f'{fk}_xmax'] = float(xmax)
    # 4.4 MMLU "10배 적은 토큰" (그림 11)
    f11 = FIGS['fig11']; ed, mx = f11['FineWeb-Edu'], f11['Matrix']
    matrix_final = at(mx, 350); matrix_tail = tailmean(mx, 300, 350)
    # Edu가 처음으로 Matrix 최종 값에 도달하는 토큰
    def first_cross(pts, level):
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if y0 < level <= y1: return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))
        return None
    res['fig11'] = dict(matrix_final=matrix_final, matrix_tail300_350=matrix_tail, edu_cross_matrix_final=first_cross(ed, matrix_final),
                        edu_cross_0336=first_cross(ed, 33.6), matrix_cross_0336=first_cross(mx, 33.6), edu_final=at(ed, 350),
                        fineweb_final=at(f11['FineWeb'], 350),
                        matrix_slope_per_100B_last=float((at(mx, 350) - at(mx, 250)) ),
                        edu_cross_matrix_tail=first_cross(ed, matrix_tail))
    sens = {}
    for lvl in (33.0, 33.4, 33.6, 33.85, 34.2):
        ce, cm = first_cross(ed, lvl), first_cross(mx, lvl)
        sens[str(lvl)] = dict(edu=ce, matrix=cm, ratio=(cm / ce if ce and cm else None))
    res['fig11']['crossing_sensitivity'] = sens
    return res
OUT['figs'] = figs_analysis()

# ---------------------------------------------------------------- 5. 그림 16 막대(350B 최종)와 자체 일관성
def fig16():
    raw = json.load(open(os.path.join(HERE, 'fig_curves.json')))
    panels = {'agg': (26, 1), 'mmlu': (26, 10), 'arc': (26, 12), 'commonsense_qa': (26, 15), 'hellaswag': (26, 23), 'openbookqa': (26, 25),
              'piqa': (26, 27), 'siqa': (26, 35), 'winogrande': (26, 38)}
    names = ['FineWeb-Edu', 'Matrix', 'Dolma1.7', 'FineWeb', 'C4', 'RefinedWeb', 'Dolma1.6', 'CC-100', 'SlimPajama', 'RedPajama2', 'The Pile', 'Oscar']
    vals = {}
    for p, (pg, ix) in panels.items():
        fr = [r for r in raw if r['page'] == pg and r['frame_idx'] == ix][0]
        tops = [b['top'] for b in fr['bars']]
        vals[p] = tops
    res = {'n_bars_per_panel': {p: len(v) for p, v in vals.items()}}
    # CC-100은 검은 막대라 색 필터에서 빠져 11개만 읽힘 -> 순서에서 CC-100을 뺀 이름표를 쓴다
    nm11 = [n for n in names if n != 'CC-100']
    table = {n: {p: vals[p][i] for p in vals} for i, n in enumerate(nm11)}
    res['bars'] = table
    res['agg_bar_minus_mean_of_8_panels'] = {n: table[n]['agg'] - float(np.mean([table[n][t] for t in TASKS])) for n in nm11}
    res['edu_minus_fineweb'] = {p: table['FineWeb-Edu'][p] - table['FineWeb'][p] for p in vals}
    return res
OUT['fig16'] = fig16()

def agg_hypothesis():
    d = pd.read_csv(os.path.join(ROOT, 'data', 'eval_results.csv')); f = d[d.steps == d.steps.max()].set_index('runname')
    fig10 = OUT['figs']['fig10_final']; b16 = OUT['fig16']['bars']
    figv = {'C4': fig10['C4'], 'FineWeb (ours)': fig10['FineWeb'], 'RefineWeb': fig10['RefinedWeb'], 'Dolma': fig10['Dolma1.6'], 'SlimPajama': fig10['SlimPajama'],
            'RedPajama2': b16['RedPajama2']['agg'], 'The Pile': b16['The Pile']['agg']}
    hyp = {}
    for n, fv in figv.items():
        m1 = float(np.mean([f.loc[n, t + '/acc_norm'] for t in TASKS]) * 100)
        m2 = float(np.mean([max(f.loc[n, t + '/acc'], f.loc[n, t + '/acc_norm']) for t in TASKS]) * 100)
        hyp[n] = dict(fig=fv, csv_acc_norm_mean=m1, csv_max_acc_norm_mean=m2, gap_norm=fv - m1, gap_max=fv - m2)
    return dict(per_dataset=hyp, mean_abs_gap_norm=float(np.mean([abs(v['gap_norm']) for v in hyp.values()])),
                mean_abs_gap_max=float(np.mean([abs(v['gap_max']) for v in hyp.values()])),
                mean_gap_norm=float(np.mean([v['gap_norm'] for v in hyp.values()])))
OUT['agg_hypothesis'] = agg_hypothesis()

# ---------------------------------------------------------------- 6. 표 2 (16개 휴리스틱 필터, 논문 부록 E.4)
TABLE2 = [  # (지표, 임계, 집계 정확도 %, 제거 토큰 %)
    ('lines-with-punct-ratio', '>= 0.12', 42.85, 10.14), ('duplicated-line-char-ratio', '<= 0.01', 42.78, 12.47),
    ('lines-with-punct-ratio', '>= 0.12 or = 0', 42.72, 5.82), ('lines-shorter-30-ratio', '<= 0.67', 42.65, 3.37),
    ('line-with-most-3-words-ratio', '<= 0.49', 42.61, 2.51), ('duplicate-(5-10)-grams-char-ratio', '<= ...', 42.60, 10.92),
    ('lines-with-punct-ratio', '>= 0.08 or = 0', 42.59, 3.42), ('top-(2,3,4)-gram-char-ratio', '<= ...', 42.58, 56.71),
    ('lines-shorter-30-ratio', '0.69', 42.58, 3.73), ('avg-words-per-line', '>= 7', 42.56, 2.32), ('lines-shorter-30-ratio', '<= 0.5', 42.53, 11.17),
    ('avg-words-per-line', '>= 5', 42.39, 0.83), ('avg-words-per-line', '>= 9', 42.27, 4.47), ('avg-line-length-0.5-sampling', '>= 56', 42.93, 3.24),
    ('avg-line-length', '>= 56', 42.12, 6.48), ('avg-line-length-0.5-sampling', '>= 40', 42.03, 1.50)]
def table2():
    acc = np.array([r[2] for r in TABLE2]); rem = np.array([r[3] for r in TABLE2])
    res = dict(n=len(acc), mean=float(acc.mean()), sd=float(acc.std(ddof=1)), min=float(acc.min()), max=float(acc.max()))
    res['top3_listed_order'] = [list(r) for r in TABLE2[:3]]
    # 귀무: 모든 필터 효과 0, 관측 SD가 순수 잡음이라면 16개 중 최댓값-평균의 기대치 = ~1.77 SD
    res['expected_max_minus_mean_if_noise'] = float(1.7660 * acc.std(ddof=1))
    res['observed_max_minus_mean'] = float(acc.max() - acc.mean())
    # 필터가 걸러 낸 토큰 비율과 점수의 상관(제거가 많을수록 좋은가)
    res['spearman_acc_vs_removed'] = float(stats.spearmanr(acc, rem).statistic)
    base = OUT['figs']['fig7_end']['baseline']
    res['baseline_fig7_end'] = base
    res['n_below_baseline'] = int((acc < base).sum()); res['n_above_baseline'] = int((acc > base).sum())
    res['best_gain_over_baseline'] = float(acc.max() - base)
    res['fig7_end_minus_baseline'] = {k: v - base for k, v in OUT['figs']['fig7_end'].items()}
    res['fig7_tail_minus_baseline'] = {k: v - OUT['figs']['fig7_tail']['baseline'] for k, v in OUT['figs']['fig7_tail'].items()}
    return res
OUT['table2'] = table2()

# ---------------------------------------------------------------- 7. FineWeb-Edu 분류기 (공식 모델 카드의 보류 집합 혼동행렬 46,867개)
CONF = np.array([[2791, 2858, 45, 0, 0, 0], [919, 22343, 3180, 69, 1, 0], [3, 3225, 6330, 757, 7, 0],
                 [1, 66, 1473, 1694, 173, 0], [0, 4, 98, 420, 283, 2], [0, 0, 18, 85, 21, 1]])
def classifier():
    C = CONF; n = C.sum()
    res = dict(n=int(n), support=C.sum(1).tolist(), pred_counts=C.sum(0).tolist())
    po = np.trace(C) / n; pe = (C.sum(0) * C.sum(1)).sum() / n ** 2
    res['accuracy'] = float(po); res['kappa_unweighted'] = float((po - pe) / (1 - pe))
    k = C.shape[0]; w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float) / (k - 1) ** 2
    E = np.outer(C.sum(1), C.sum(0)) / n
    res['kappa_quadratic'] = float(1 - (w * C).sum() / (w * E).sum())
    res['within_1'] = float(sum(C[i, j] for i in range(k) for j in range(k) if abs(i - j) <= 1) / n)
    # 이진(>=3)
    tp = C[3:, 3:].sum(); fn = C[3:, :3].sum(); fp = C[:3, 3:].sum(); tn = C[:3, :3].sum()
    p = tp / (tp + fp); r = tp / (tp + fn); f1p = 2 * p * r / (p + r)
    pn = tn / (tn + fn); rn = tn / (tn + fp); f1n = 2 * pn * rn / (pn + rn)
    res['binary'] = dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), precision_pos=float(p), recall_pos=float(r), f1_pos=float(f1p),
                         precision_neg=float(pn), recall_neg=float(rn), f1_neg=float(f1n), f1_macro=float((f1p + f1n) / 2),
                         f1_weighted=float((f1p * (tp + fn) + f1n * (tn + fp)) / n), base_rate_true=float((tp + fn) / n), pred_rate=float((tp + fp) / n),
                         accuracy=float((tp + tn) / n), kappa=None)
    po2 = (tp + tn) / n; pe2 = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n ** 2
    res['binary']['kappa'] = float((po2 - pe2) / (1 - pe2))
    # 임계 선택 불확실성: F1_pos의 부트스트랩(혼동행렬 셀을 다항분포로 재표집)
    rng = np.random.default_rng(0); probs = (C / n).ravel(); f1s = []; macros = []
    for _ in range(2000):
        s = rng.multinomial(int(n), probs).reshape(C.shape)
        tp_, fn_, fp_, tn_ = s[3:, 3:].sum(), s[3:, :3].sum(), s[:3, 3:].sum(), s[:3, :3].sum()
        p_, r_ = tp_ / (tp_ + fp_), tp_ / (tp_ + fn_); f = 2 * p_ * r_ / (p_ + r_)
        pn_, rn_ = tn_ / (tn_ + fn_), tn_ / (tn_ + fp_); fn2 = 2 * pn_ * rn_ / (pn_ + rn_)
        f1s.append(f); macros.append((f + fn2) / 2)
    res['binary']['f1_pos_ci95'] = [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]
    res['binary']['f1_macro_ci95'] = [float(np.percentile(macros, 2.5)), float(np.percentile(macros, 97.5))]
    # 보존 비율: 1.3T / 15T 토큰
    res['kept_token_fraction_paper'] = 1.3 / 15
    # 임계값별(>=t) 예측 양성 비율과 정밀도(Llama 기준)
    thr = {}
    for t in (1, 2, 3, 4, 5):
        tp_, fp_, fn_ = C[t:, t:].sum(), C[:t, t:].sum(), C[t:, :t].sum()
        thr[str(t)] = dict(pred_rate=float((tp_ + fp_) / n), precision=float(tp_ / (tp_ + fp_)) if tp_ + fp_ else None, recall=float(tp_ / (tp_ + fn_)))
    res['by_threshold'] = thr
    # 분류기 정밀도 76%이면 보존된 문서의 24%는 Llama 기준 3점 미만
    res['llama_below3_in_kept'] = float(1 - p)
    # 샘플 수 불일치: 논문 460,000 = 410,000 + 50,000, 공개 주석 467,424, 보류 46,867
    res['sample_counts'] = dict(paper_total=460000, paper_train=410000, paper_val=50000, annotations_dataset=467424, model_card_train=450000, model_card_holdout=46867)
    return res
OUT['classifier'] = classifier()

# ---------------------------------------------------------------- 8. FineWeb-Edu 이득의 표본 오차 (그림 16 막대, 350B)
def edu_gain():
    b = OUT['fig16']['bars']; res = {}
    for t in TASKS:
        a, c = b['FineWeb-Edu'][t] / 100, b['FineWeb'][t] / 100
        se = math.sqrt(se_task(t, a) ** 2 + se_task(t, c) ** 2)
        z = (a - c) / se; res[t] = dict(gain_points=100 * (a - c), se_points=100 * se, z=float(z), p=float(2 * (1 - stats.norm.cdf(abs(z)))))
    sel = {t: res[t]['gain_points'] for t in TASKS}
    res['sum_gain_8'] = float(sum(sel.values()))
    res['gain_without_mmlu_arc_obqa'] = float(sum(v for t, v in sel.items() if t not in ('mmlu', 'arc', 'openbookqa')) / 8)
    res['gain_from_mmlu_arc_obqa_in_agg'] = float(sum(sel[t] for t in ('mmlu', 'arc', 'openbookqa')) / 8)
    return res
OUT['edu_gain'] = edu_gain()

json.dump(OUT, open(os.path.join(HERE, 'results.json'), 'w'), indent=1, default=float)
print('ok')
