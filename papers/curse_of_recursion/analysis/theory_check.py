"""4절 이론 식 검산 (닫힌 식과 정확한 선형대수만 쓴다. 몬테카를로 재표본은 하지 않는다).

(A) 1차원 가우시안 재귀 적합: 정확한 E[R_W2], Var[R_W2], Var(X^n)를 s_k = sqrt(chi2_{M-1}/(M-1))의 적률로 계산해
    논문 식 4, 5(arXiv v3)와 v1의 식 4, 그리고 점근 계수와 비교한다.
(B) 로그 변동: sigma_n의 중앙값·분위수 (log sigma_n^2 = sum log s_k^2, digamma/trigamma 정확 적률 + 정규 근사),
    MLE 분산 추정이면 기댓값에서도 줄어드는 비율.
(C) 이산 분포: 재표본-재적합 사슬(Wright-Fisher)의 흡수 확률·시간을 정확히 계산 (M<=30, K=3).
(D) 그림 4(단일 실행)의 |sigma_n - 1| 곡선이 (B)의 이론 분위수 안에 있는지 (fig4_check는 PDF 벡터에서 읽음).
사용: python3 -I theory_check.py <paper.pdf> <out.json>
"""
import sys, json, math, itertools
import numpy as np
import mpmath as mp
import pymupdf
from scipy.special import digamma, polygamma
from scipy.stats import norm

mp.mp.dps = 60

def smom(M, k):
    """E[s^k], s^2 ~ chi2_{M-1}/(M-1)."""
    nu = M - 1
    return (mp.mpf(2) / nu) ** (mp.mpf(k) / 2) * mp.gamma((nu + k) / mp.mpf(2)) / mp.gamma(mp.mpf(nu) / 2)

def exact_risk(Ms, sigma2=1):
    """gens 0..n의 표본 크기 Ms로 n+1번 적합한 뒤의 E[R], Var[R] (정확)."""
    N = len(Ms)
    m = {k: [smom(M, k) for M in Ms] for k in (1, 2, 3, 4)}
    inv = [mp.mpf(1) / M for M in Ms]
    ER = sum(inv) + 2 * (1 - mp.fprod(m[1]))
    # E[A^2] = 3 sum_{i,j} E[Q_i Q_j]/(M_i M_j), Q_i = prod_{k<=i} s_k^2 (k=1..i, s_k는 Ms[k-1]에서)
    def EQQ(i, j):
        lo = min(i, j)
        return mp.fprod(m[4][:lo]) if lo > 0 else mp.mpf(1)
    EA2 = 3 * sum(EQQ(i, j) * inv[i] * inv[j] for i in range(N) for j in range(N))
    # E[A B] = sum_i (1/M_i) E[Q_i (P^2 - 2P + 1)]
    EAB = 0
    for i in range(N):
        Qi_P2 = mp.fprod(m[4][:i]) if i > 0 else mp.mpf(1)
        Qi_P = (mp.fprod(m[3][:i]) if i > 0 else mp.mpf(1)) * (mp.fprod(m[1][i:]) if i < N else mp.mpf(1))
        EAB += inv[i] * (Qi_P2 - 2 * Qi_P + 1)
    EP = [mp.fprod(m[1]), mp.fprod(m[2]), mp.fprod(m[3]), mp.fprod(m[4])]
    EB2 = EP[3] - 4 * EP[2] + 6 * EP[1] - 4 * EP[0] + 1
    ER2 = EA2 + 2 * EAB + EB2
    return ER, ER2 - ER ** 2

def eq4(Ms): return mp.mpf(3) / 2 * sum(mp.mpf(1) / M for M in Ms)
def eq4_v1(Ms): return sum(mp.mpf(1) / M for M in Ms[:-1]) + mp.mpf(3) / (2 * Ms[-1])
def eq5(Ms):
    n = len(Ms); s = mp.mpf(0)
    for i in range(n):
        s += 3 / mp.mpf(Ms[i]) ** 2
        for j in range(n):
            if i != j: s += 4 / (mp.mpf(Ms[i]) * Ms[j])
    return s / 2

def part_A():
    out = {'rows': []}
    for M in (30, 100, 1000, 100000):
        for N in (1, 2, 5, 10, 100):
            Ms = [M] * N
            ER, V = exact_risk(Ms)
            out['rows'].append({'M': M, 'N': N, 'E_exact': float(ER), 'E_eq4_v3': float(eq4(Ms)), 'E_eq4_v1': float(eq4_v1(Ms)),
                                'ratio_eq4_v3': float(eq4(Ms) / ER), 'ratio_eq4_v1': float(eq4_v1(Ms) / ER),
                                'Var_exact': float(V), 'Var_eq5': float(eq5(Ms)),
                                'ratio_eq5': float(eq5(Ms) / V), 'Var_exact_times_M2_over_N2': float(V * M ** 2 / N ** 2)})
    # E[R]의 극한: M 고정, N -> 큰 값. 정확식은 N/M + 2(1-c^N)
    lim = []
    for M in (100, 1000):
        for N in (1, 10, 100, 1000, 10000):
            ER, _ = exact_risk([M] * N) if N <= 100 else (mp.mpf(N) / M + 2 * (1 - smom(M, 1) ** N), None)
            lim.append({'M': M, 'N': N, 'E_exact': float(ER), 'mean_part': N / M, 'sigma_part': float(2 * (1 - smom(M, 1) ** N))})
    out['limit'] = lim
    # 총 분산 Var(X^n) = sigma^2 (1 + sum_{i<n} 1/M_i): 정확 (E sigma_n^2 = sigma^2, Var mu_n = sum 1/M_i)
    out['varX_note'] = 'E[sigma_n^2]=sigma^2 (비편향), Var(mu_n)=sigma^2 sum_{i<n} 1/M_i, 정확히 1+n/M'
    return out

def part_B():
    rows = []
    for M in (100, 1000, 10000, 100000):
        nu = M - 1
        mu = float(digamma(nu / 2) + math.log(2 / nu))      # E log s^2
        v = float(polygamma(1, nu / 2))                      # Var log s^2
        n_half = math.log(0.25) / mu                          # 중앙값 sigma_n^2가 1/4(= sigma가 1/2)가 되는 세대
        row = {'M': M, 'E_log_s2': mu, 'Var_log_s2': v, 'gens_median_sigma_half': n_half, 'n_half_over_M': n_half / M, 'mle_gens_E_sigma2_half': math.log(0.5) / math.log((M - 1) / M)}
        for n in (10, 100, 1000):
            m_log = n * mu / 2; sd = math.sqrt(n * v / 4)
            row[f'median_sigma_n{n}'] = math.exp(m_log)
            row[f'sigma_q05_q95_n{n}'] = [math.exp(m_log + norm.ppf(q) * sd) for q in (0.05, 0.95)]
        rows.append(row)
    return rows

def part_C():
    """K=3 범주, 크기 M, 매 세대 경험 빈도로 다항 재표본. 정확한 흡수 확률과 기대 흡수 시간."""
    res = []
    for M in (10, 20, 30):
        states = [(a, b, M - a - b) for a in range(M + 1) for b in range(M + 1 - a)]
        idx = {s: i for i, s in enumerate(states)}
        n = len(states)
        T = np.zeros((n, n))
        lf = [math.lgamma(k + 1) for k in range(M + 2)]
        for s in states:
            pr = [c / M for c in s]
            for t in states:
                lp = lf[M] - sum(lf[c] for c in t)
                ok = True
                for c, p in zip(t, pr):
                    if c > 0 and p == 0: ok = False
                    if c > 0 and p > 0: lp += c * math.log(p)
                if ok: T[idx[s], idx[t]] = math.exp(lp)
        absorbing = [i for i, s in enumerate(states) if max(s) == M]
        trans = [i for i in range(n) if i not in absorbing]
        Q = T[np.ix_(trans, trans)]; R = T[np.ix_(trans, absorbing)]
        I = np.eye(len(trans))
        B = np.linalg.solve(I - Q, R)               # 흡수 확률
        t_abs = np.linalg.solve(I - Q, np.ones(len(trans)))  # 기대 흡수 시간
        q = np.array([0.6, 0.3, 0.1])
        # 초기 상태: D_0는 p0=q에서 M개 i.i.d. 추출 (다항)
        init = np.zeros(n)
        for s in states:
            lp = lf[M] - sum(lf[c] for c in s) + sum(c * math.log(p) for c, p in zip(s, q) if c > 0)
            init[idx[s]] = math.exp(lp)
        # 흡수 상태 a_j (범주 j에서 고정)
        absorb_cat = {i: states[i].index(M) for i in absorbing}
        P_end = np.zeros(3); ET = 0.0
        for k, i in enumerate(trans):
            for jj, ai in enumerate(absorbing):
                P_end[absorb_cat[ai]] += init[i] * B[k, jj]
            ET += init[i] * t_abs[k]
        for i in absorbing: P_end[absorb_cat[i]] += init[i]
        # 첫 세대에서 이미 흡수된 상태 시간 0
        # 범주 3(q=0.1)이 첫 번째 재표본 뒤 사라질 확률: 현재 세대에서 그 범주 개수 c이면 (1-c/M)^M
        p_lost_first = sum(init[idx[s]] * (1 - s[2] / M) ** M for s in states)
        res.append({'M': M, 'n_states': n, 'P_end_in_category': P_end.tolist(), 'q': q.tolist(), 'E_abs_time': ET,
                    'E_abs_time_over_M': ET / M, 'P_cat3_lost_after_one_resample': p_lost_first,
                    'approx_exp(-M q3)': math.exp(-M * 0.1)})
    # 단일 범주의 한 세대 소실 확률 (1-q)^M vs e^{-Mq}, q = c/M
    loss = [{'M': M, 'q': c / M, 'p_loss_one_gen': (1 - c / M) ** M, 'exp(-c)': math.exp(-c)} for M in (100, 10000, 1000000) for c in (0.5, 1, 3)]
    return {'wf': res, 'one_gen_loss': loss}

def part_D(pdf):
    doc = pymupdf.open(pdf); page = doc[6]
    dr = page.get_drawings()
    cols = [(0.122, 0.467, 0.706), (1.0, 0.498, 0.055), (0.173, 0.627, 0.173), (0.839, 0.153, 0.157), (0.58, 0.404, 0.741), (0.549, 0.337, 0.294), (0.89, 0.467, 0.761)]
    Ms = [100, 500, 1000, 10000, 100000, 1000000, 10000000]
    # 그림 4(b)(표준편차 패널): 프레임 x 335.3-500.6, y 98.5-208.6. y 눈금은 1.0 (103.55) ... 0.0 (203.62)
    y_of = lambda py: 1.0 - (py - 103.55) / (203.62 - 103.55)
    # x 눈금: 10^0..10^3가 340.49 + 50.12 k 근처 (그림의 눈금 라벨 3개씩 중복돼 읽힘; 아래에서 검산)
    X0, DEC = 340.49, 50.12
    curves = {}
    for d in dr:
        if d['type'] != 's' or len(d['items']) < 8: continue
        r = d['rect']
        if not (335.3 <= (r.x0 + r.x1) / 2 <= 500.6 and 98.5 <= (r.y0 + r.y1) / 2 <= 208.6): continue
        for ci, c in enumerate(cols):
            if all(abs(a - b) < 0.01 for a, b in zip(d['color'], c)):
                pts = []
                for it in d['items']:
                    if it[0] == 'l':
                        if not pts: pts.append(it[1])
                        pts.append(it[2])
                curves[ci] = [((p.x - X0) / DEC, y_of(p.y)) for p in pts]
    rows = []
    for ci, pts in sorted(curves.items()):
        M = Ms[ci]
        nu = M - 1
        mu = float(digamma(nu / 2) + math.log(2 / nu)); v = float(polygamma(1, nu / 2))
        for tgt in (10, 100, 1000):
            lx = math.log10(tgt)
            p = min(pts, key=lambda q: abs(q[0] - lx))
            if abs(p[0] - lx) > 0.05: continue
            d = p[1]            # |sigma_n - 1|
            n = tgt
            mlog = n * mu / 2; sd = math.sqrt(n * v / 4)
            # sigma < 1 가정 (|sigma-1| = 1 - sigma)
            sig = 1 - d
            if sig <= 1e-6: z = None; pcdf = None; z_mle = None
            else:
                z = (math.log(sig) - mlog) / sd; pcdf = float(norm.cdf(z))
                # MLE 분산(ddof=0) 가정: 매 세대 log sigma^2에 log((M-1)/M)가 더해진다
                mlog_mle = n * (mu + math.log((M - 1) / M)) / 2
                z_mle = (math.log(sig) - mlog_mle) / sd
            rows.append({'M': M, 'n': n, 'x_read_log10': p[0], 'abs_sigma_minus_1': d, 'sigma_if_below_1': sig, 'theory_median_sigma': math.exp(mlog), 'z_log_sigma': z, 'cdf': pcdf, 'z_mle': z_mle})
    zs = [r['z_log_sigma'] for r in rows if r['z_log_sigma'] is not None and r['M'] <= 1000000]
    zm = [r['z_mle'] for r in rows if r['z_mle'] is not None and r['M'] <= 1000000]
    fin = [r for r in rows if r['n'] == 1000 and r['z_log_sigma'] is not None]
    summ = {'n_points': len(zs), 'mean_z_unbiased': float(np.mean(zs)), 'mean_z2_unbiased': float(np.mean(np.square(zs))),
            'mean_z_mle': float(np.mean(zm)), 'mean_z2_mle': float(np.mean(np.square(zm))),
            'final_gen_mean_z_unbiased': float(np.mean([r['z_log_sigma'] for r in fin])), 'final_gen_mean_z_mle': float(np.mean([r['z_mle'] for r in fin])),
            'note': '같은 곡선의 세 시점은 상관이 있다. 곡선(M) 7개가 독립 단일 실행.'}
    return {'x_calib': {'X0': X0, 'decade_px': DEC}, 'rows': rows, 'summary': summ}

if __name__ == '__main__':
    out = {'A': part_A(), 'B': part_B(), 'C': part_C(), 'D': part_D(sys.argv[1])}
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
    print('A (M, N, E_exact, ratio_eq4_v3, ratio_eq4_v1, Var_exact, ratio_eq5)')
    for r in out['A']['rows']:
        print(r['M'], r['N'], f"{r['E_exact']:.4g} {r['ratio_eq4_v3']:.4f} {r['ratio_eq4_v1']:.4f} {r['Var_exact']:.4g} {r['ratio_eq5']:.4f} {r['Var_exact_times_M2_over_N2']:.4f}")
    print('limit', [(r['M'], r['N'], round(r['E_exact'], 3), round(r['mean_part'], 3), round(r['sigma_part'], 3)) for r in out['A']['limit']])
    for r in out['B']: print('B', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, list)})
    for r in out['C']['wf']: print('C', r)
    for r in out['D']['rows']: print('D', r['M'], r['n'], round(r['z_log_sigma'], 2) if r['z_log_sigma'] is not None else None, round(r['z_mle'], 2) if r['z_mle'] is not None else None)
    print('D summary', out['D']['summary'])
