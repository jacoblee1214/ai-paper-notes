"""A Theoretical Analysis of Test-Driven Code Generation (arXiv:2602.06098v4)의 최소 구현.

모델 호출 없이 numpy만 쓴다. 논문의 정리를 합성 분포에서 닫힌 식과 몬테카를로로 대조한다.

A. 기능적 유사도와 추정량 (논문 3절)
   - Prop 3.3  s-유사도는 양의 준정부호(PSD) 커널이다.
   - Thm 3.8   sim >= 1-eps 이면 |p(N_c) - p(N_c')| <= sqrt(2 eps).
   - Thm 3.9   몬테카를로 추정량 (Zbar)^s 는 s>1이면 위로 편향된다(젠센).
   - Thm 3.10  SNR(soft)/SNR(hard) >= m (1/mu)^(m-1) (1-mu^m)/(1-mu) >= m^2.
B. 선택(MaxPass soft/hard) 정확 성공 확률
   논문에 없는 확장이다. 코드의 정답 확률 p, 테스트 칸 통과 확률(정답 코드 alpha, 오답 코드 beta),
   테스트 묶음이 잘못 정렬될(정답 코드를 떨어뜨리는) 확률 lam을 두고 순서통계로 닫힌 식을 구한다.
C. 합의(다수 클래스) 선택: 후보 간 오류 상관이 결론을 바꾸는 정도(논문에 없는 확장).
D. 역프롬프트(Thompson 표집) 장난감: 피드백이 r_obs만 알려 주면 성공 확률이 sum(pi^2)(충돌 확률)에서 멈추고,
   정답 테스트(r까지 알려 줌)이면 1로 간다. 논문 Cor 4.2, 4.3절의 구조를 유한 가설 공간에서 정확히 돌린다.
   같은 모형에서 합의 선택의 천장은 max(pi)라 sum(pi^2) 이상이다(논문에 없는 우리 유도).

실행: python3 -I analysis/minimal_impl.py  (CPU 수십 초, analysis/minimal_impl_results.json 저장)
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from math import comb

import numpy as np


# =============================================================================================
# A. 기능적 유사도, 편향, SNR
# =============================================================================================
def cell_pmf(k: int, q: float) -> np.ndarray:
    """한 테스트 묶음(k칸)에서 두 코드의 칸별 일치가 독립 Bernoulli(q)일 때 Z = (일치 칸 수)/k 의 분포.
    반환: 길이 k+1 확률 벡터 (Z = j/k)."""
    return np.array([comb(k, j) * q**j * (1 - q) ** (k - j) for j in range(k + 1)])


def z_stats(pmf: np.ndarray):
    """(mu, var, p1) = (E[Z], Var[Z], P[Z=1])."""
    vals = np.arange(len(pmf)) / (len(pmf) - 1)
    mu = float((vals * pmf).sum())
    var = float(((vals - mu) ** 2 * pmf).sum())
    return mu, var, float(pmf[-1])


def snr_soft(pmf: np.ndarray, m: int) -> float:
    """soft 추정량(묶음 m개의 Z 평균)의 SNR = E^2/Var = m mu^2 / Var(Z)  (증명 첫 줄)."""
    mu, var, _ = z_stats(pmf)
    return m * mu**2 / var


def snr_hard(pmf: np.ndarray, m: int) -> float:
    """hard 추정량(모든 묶음에서 Z=1이면 1)의 SNR = p1^m / (1 - p1^m)  (베르누이)."""
    _, _, p1 = z_stats(pmf)
    return p1**m / (1 - p1**m)


def snr_ratio_bound(mu: float, m: int) -> float:
    """Thm 3.10의 하한 m (1/mu)^(m-1) (1-mu^m)/(1-mu)."""
    return m * (1 / mu) ** (m - 1) * (1 - mu**m) / (1 - mu)


def snr_mc(pmf: np.ndarray, m: int, rng: np.random.Generator, reps: int = 400_000):
    """같은 두 추정량의 SNR을 시뮬레이션으로 잰다. 반환 (soft, hard)."""
    k = len(pmf) - 1
    z = rng.choice(k + 1, size=(reps, m), p=pmf) / k
    soft = z.mean(axis=1)
    hard = (z == 1.0).all(axis=1).astype(float)
    return soft.mean() ** 2 / soft.var(), hard.mean() ** 2 / hard.var()


def mean_zbar_pow(pmf: np.ndarray, m: int, s: int) -> float:
    """E[(Zbar_m)^s] 정확값: m개 Z의 합 분포를 합성곱으로 구한다 (Thm 3.9의 편향 확인용)."""
    dist = np.array([1.0])
    for _ in range(m):
        dist = np.convolve(dist, pmf)
    zbar = np.arange(len(dist)) / ((len(pmf) - 1) * m)
    return float((dist * zbar**s).sum())


def population_outputs(rng, n_codes=60, n_suites=12, k=6, n_classes=5, n_out=3, flip=0.08):
    """합성 코드 집단: 코드는 잠재 클래스(기본 행동)를 갖고, 칸 출력은 클래스의 기본 출력에서 확률 flip으로 바뀐다.
    반환 (outputs[n_codes, n_suites, k], class_of_code)."""
    base = rng.integers(0, n_out, size=(n_classes, n_suites, k))
    cls = rng.integers(0, n_classes, size=n_codes)
    out = base[cls].copy()
    flips = rng.random(out.shape) < flip
    out[flips] = rng.integers(0, n_out, size=int(flips.sum()))
    return out, cls


def gram(outputs: np.ndarray, s: int = 1) -> np.ndarray:
    """경험적 p(t)(주어진 묶음들에 대한 균등분포)에서의 s-유사도 행렬 (정의 3.1)."""
    n = outputs.shape[0]
    g = np.zeros((n, n))
    for i in range(n):
        eq = (outputs[i][None] == outputs).mean(axis=2)  # (n, suites): 묶음별 일치 비율
        g[i] = eq.mean(axis=1)
    return g**s


def smoothing_bound_check(g: np.ndarray):
    """Thm 3.8: p(N_c) = 모든 코드에 대한 평균 유사도(균등 p(c)). 모든 쌍에서
    |p(N_c) - p(N_c')| <= sqrt(2 (1 - sim(c,c'))) 이 성립하는지, 그리고 최대 비(좌/우)를 돌려준다."""
    pn = g.mean(axis=1)
    diff = np.abs(pn[:, None] - pn[None, :])
    bound = np.sqrt(2 * np.clip(1 - g, 0, None))
    iu = np.triu_indices(len(pn), 1)
    d, b = diff[iu], bound[iu]
    return bool((d <= b + 1e-12).all()), float((d / np.maximum(b, 1e-12)).max())


# =============================================================================================
# B. MaxPass 선택의 정확 성공 확률 (soft/hard)
# =============================================================================================
def binom_pmf(n: int, p: float) -> np.ndarray:
    return np.array([comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n + 1)])


def _pick_correct(K: int, W: int, fc: np.ndarray, fw: np.ndarray) -> float:
    """정답 K개, 오답 W개가 점수 pmf fc, fw를 독립으로 가질 때 최고점 동점을 무작위로 풀어 정답이 뽑힐 확률.
    최고점 s에서 정답 a, 오답 b가 동점이고 나머지는 s 미만: sum comb * ... * a/(a+b)."""
    if K == 0:
        return 0.0
    L = max(len(fc), len(fw))
    fc = np.pad(fc, (0, L - len(fc)))
    fw = np.pad(fw, (0, L - len(fw)))
    gc = np.cumsum(fc) - fc
    gw = np.cumsum(fw) - fw
    total = 0.0
    for a in range(K + 1):
        for b in range(W + 1):
            if a + b == 0:
                continue
            term = comb(K, a) * comb(W, b) * fc**a * gc ** (K - a) * fw**b * gw ** (W - b)
            total += float(term.sum()) * a / (a + b)
    return total


def score_pmfs(m, k, alpha, beta, j, mode):
    """묶음 m개 중 j개가 잘못 정렬됐을 때 정답 코드와 오답 코드의 점수 pmf.
    soft: 통과한 칸 수. hard: 모든 k칸을 통과한 묶음 수.
    잘못 정렬된 묶음에서는 정답 코드의 칸 통과율이 beta, 오답 코드는 alpha로 뒤바뀐다."""
    if mode == "soft":
        fc = np.convolve(binom_pmf((m - j) * k, alpha), binom_pmf(j * k, beta))
        fw = np.convolve(binom_pmf((m - j) * k, beta), binom_pmf(j * k, alpha))
    elif mode == "hard":
        fc = np.convolve(binom_pmf(m - j, alpha**k), binom_pmf(j, beta**k))
        fw = np.convolve(binom_pmf(m - j, beta**k), binom_pmf(j, alpha**k))
    else:
        raise ValueError(mode)
    return fc, fw


def select_prob(n, p, m, k, alpha, beta, lam=0.0, mode="soft") -> float:
    """MaxPass(soft/hard)가 정답 코드를 고를 확률 (닫힌 식). 후보 n개, 정답 확률 p, 묶음 m개 x k칸."""
    total = 0.0
    for j in range(m + 1):
        wj = comb(m, j) * lam**j * (1 - lam) ** (m - j)
        if wj == 0:
            continue
        fc, fw = score_pmfs(m, k, alpha, beta, j, mode)
        for K in range(1, n + 1):
            wk = comb(n, K) * p**K * (1 - p) ** (n - K)
            total += wj * wk * _pick_correct(K, n - K, fc, fw)
    return total


def lam_break_even(n, p, m, k, alpha, beta, mode="soft", tol=1e-6) -> float:
    """선택 성공 확률이 무작위 선택(= p)과 같아지는 잘못 정렬 확률 lam (이분법). lam=0에서 이득이 없으면 0,
    lam=1에서도 p 이상이면 1을 돌려준다. 성공 확률이 lam에 대해 줄어든다고 가정한다(시험에서 확인)."""
    f = lambda lam: select_prob(n, p, m, k, alpha, beta, lam, mode) - p
    if f(0.0) <= 0:
        return 0.0
    if f(1.0) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def select_mc(n, p, m, k, alpha, beta, lam=0.0, mode="soft", trials=200_000, seed=0) -> float:
    """같은 성공 확률을 시뮬레이션으로 (칸 단위 베르누이를 직접 뽑는다)."""
    rng = np.random.default_rng(seed)
    correct = rng.random((trials, n)) < p
    mis = rng.random((trials, m)) < lam  # 묶음별 잘못 정렬 여부 (후보 사이에 공유)
    # 칸별 통과 확률: 정답 코드는 정렬 시 alpha, 오정렬 시 beta. 오답 코드는 반대.
    pc = np.where(mis, beta, alpha)[:, :, None]  # (trials, m, 1)
    pw = np.where(mis, alpha, beta)[:, :, None]
    cells = rng.random((trials, n, m, k))
    pass_prob = np.where(correct[:, :, None, None], pc[:, None], pw[:, None])
    passed = cells < pass_prob  # (trials, n, m, k)
    if mode == "soft":
        score = passed.sum(axis=(2, 3))
    else:
        score = passed.all(axis=3).sum(axis=2)
    pick = np.argmax(score + rng.random(score.shape) * 0.5, axis=1)  # 동점은 무작위
    return float(correct[np.arange(trials), pick].mean())


# =============================================================================================
# C. 합의(다수 클래스) 선택과 오류 상관
# =============================================================================================
def class_probs(p: float, n_classes: int, rho: float) -> np.ndarray:
    """정답 클래스 확률 p. 오답 질량 1-p를 n_classes-1개 오답 클래스에 나누되, 비율 rho만큼을 한 개의 공통 오답 클래스에
    몰고 나머지 (1-rho)는 모든 오답 클래스에 고르게 둔다. rho=0은 오류가 고르게 흩어진 독립에 가까운 경우,
    rho=1은 모든 오답이 같은 오답인 완전 상관이다."""
    if n_classes < 3:
        raise ValueError("n_classes >= 3")
    spread = (1 - p) * (1 - rho) / (n_classes - 1)
    return np.array([p, (1 - p) * rho + spread] + [spread] * (n_classes - 2))


def _compositions(n, parts):
    if parts == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, parts - 1):
            yield (i,) + rest


def plurality_prob(probs, n: int) -> float:
    """후보 n개를 클래스 분포 probs에서 독립 표집해 최다 클래스를 고를 때(동점 무작위) 클래스 0이 뽑힐 확률 (정확, 열거)."""
    probs = np.asarray(probs, float)
    J = len(probs)
    logf = [0.0] * (n + 2)
    for i in range(1, n + 2):
        logf[i] = logf[i - 1] + np.log(i)
    total = 0.0
    for cnt in _compositions(n, J):
        top = max(cnt)
        if cnt[0] != top or any(c > 0 and pr == 0 for c, pr in zip(cnt, probs)):
            continue
        tied = sum(1 for c in cnt if c == top)
        logp = logf[n] - sum(logf[c] for c in cnt) + sum(c * np.log(pr) for c, pr in zip(cnt, probs) if c > 0)
        total += np.exp(logp) / tied
    return float(total)


def plurality_mc(probs, n, trials=200_000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(probs), size=(trials, n), p=probs)
    counts = np.stack([(draws == c).sum(axis=1) for c in range(len(probs))], axis=1)
    pick = np.argmax(counts + rng.random(counts.shape) * 0.5, axis=1)
    return float((pick == 0).mean())


# =============================================================================================
# D. Thompson 표집 장난감: 관측 보상 r_obs 만 알 때의 천장
# =============================================================================================
def ts_world(pi, n_var, q):
    """가설 h = (알고리즘 a, 환경에서 동작하는 변형 집합 S). 사전분포 pi(a) * prod(q or 1-q), S는 공집합 제외."""
    pi = np.asarray(pi, float)
    hyps, prior = [], []
    for a, pa in enumerate(pi):
        for mask in range(1, 1 << n_var):
            ns = bin(mask).count("1")
            hyps.append((a, mask))
            prior.append(pa * q**ns * (1 - q) ** (n_var - ns))
    prior = np.array(prior)
    return hyps, prior / prior.sum()


def ts_run(pi, n_var=4, q=0.5, rounds=12, feedback="obs", trials=20_000, seed=0):
    """정확한 Thompson 표집: 매 라운드 사후에서 가설 h'를 뽑고 h' 아래의 최적 행동 x=(a', v')(v'는 S'에서 균등)을 낸다.
    진짜 세계 h0는 사전분포에서 뽑는다. 보상 r(x|h)=1[a'=a(h) and v' in S(h)], r_obs(x|h)=1[v' in S(h)].
    feedback='obs'면 r_obs만, 'full'이면 r(오라클 테스트)까지 관측해 가설을 걸러 낸다.
    반환: 라운드별 성공 확률(r) 배열과 라운드별 r_obs 평균."""
    rng = np.random.default_rng(seed)
    hyps, prior = ts_world(pi, n_var, q)
    H = len(hyps)
    A = np.array([h[0] for h in hyps])
    bits = np.array([[(h[1] >> v) & 1 for v in range(n_var)] for h in hyps])  # (H, V)
    n_alg = len(pi)
    # 행동 x=(a', v')에 대해 가설별 보상: (H, X)
    X = n_alg * n_var
    xa = np.repeat(np.arange(n_alg), n_var)
    xv = np.tile(np.arange(n_var), n_alg)
    r_obs = bits[:, xv]  # (H, X)
    r_full = (A[:, None] == xa[None, :]) & (bits[:, xv] == 1)
    r_fb = r_full if feedback == "full" else r_obs.astype(bool)
    truth = rng.choice(H, size=trials, p=prior)
    alive = np.ones((trials, H), bool)
    succ, obs_mean = [], []
    cum_prior = None
    for _ in range(rounds):
        w = alive * prior[None]
        w /= w.sum(axis=1, keepdims=True)
        cum = np.cumsum(w, axis=1)
        hp = (rng.random((trials, 1)) > cum).sum(axis=1).clip(max=H - 1)  # 뽑은 가설
        key = rng.random((trials, n_var)) * bits[hp]
        vp = key.argmax(axis=1)
        x = A[hp] * n_var + vp
        succ.append(float(r_full[truth, x].mean()))
        obs_mean.append(float(r_obs[truth, x].mean()))
        fb = r_fb[truth, x]
        alive &= r_fb[:, x].T == fb[:, None]
    return np.array(succ), np.array(obs_mean)


def ts_round1_exact(pi, n_var, q):
    """1라운드 성공 확률의 닫힌 식: sum(pi^2) * P(v in S) (S 조건부 비공집합 주변확률)."""
    pi = np.asarray(pi, float)
    return float((pi**2).sum() * q / (1 - (1 - q) ** n_var))


def collision(pi) -> float:
    """충돌 확률 sum(pi^2) = 1 - Delta  (논문 4.3절)."""
    pi = np.asarray(pi, float)
    return float((pi**2).sum())


def ambiguous_selection_mc(pi, n_codes, n_suites, trials=100_000, seed=0) -> float:
    """모호한 명세 아래의 선택: 코드와 테스트 묶음이 각각 pi에서 알고리즘 해석을 독립으로 뽑고,
    코드는 해석이 같은 묶음을 통과한다(같은 알고리즘이면 칸 전부 일치). MaxPass(soft=hard)로 고르면
    묶음 해석의 다수결과 같아져 n, m -> 무한대에서 max(pi)에 간다. 진짜 알고리즘도 pi에서 뽑힌다."""
    rng = np.random.default_rng(seed)
    pi = np.asarray(pi, float)
    truth = rng.choice(len(pi), size=trials, p=pi)
    codes = rng.choice(len(pi), size=(trials, n_codes), p=pi)
    tests = rng.choice(len(pi), size=(trials, n_suites), p=pi)
    score = (codes[:, :, None] == tests[:, None, :]).sum(axis=2)
    pick = np.argmax(score + rng.random(score.shape) * 0.5, axis=1)
    return float((codes[np.arange(trials), pick] == truth).mean())


# =============================================================================================
def main(out_path=None):
    rng = np.random.default_rng(0)
    res = {}

    # A. SNR 지배, 편향, 커널
    snr_rows = []
    for k, q, m in [(6, 0.9, 3), (6, 0.9, 10), (6, 0.8, 5), (4, 0.95, 5), (10, 0.9, 5), (3, 0.5, 5)]:
        pmf = cell_pmf(k, q)
        mu = z_stats(pmf)[0]
        sr = snr_soft(pmf, m) / snr_hard(pmf, m)
        sm, hm = snr_mc(pmf, m, rng, 300_000)
        snr_rows.append({"k": k, "q": q, "m": m, "mu": mu, "ratio_exact": sr,
                         "bound": snr_ratio_bound(mu, m), "m2": m * m,
                         "ratio_mc": sm / hm if hm > 0 else None})
    res["snr"] = snr_rows
    pmf = cell_pmf(6, 0.8)
    res["bias"] = [{"s": s, "m": m, "true": z_stats(pmf)[0] ** s, "estimator_mean": mean_zbar_pow(pmf, m, s)}
                   for s in (1, 2, 4, 8) for m in (3, 10)]
    out, _ = population_outputs(rng)
    g1 = gram(out, 1)
    res["kernel"] = {"min_eig_s1": float(np.linalg.eigvalsh(g1).min()),
                     "min_eig_s4": float(np.linalg.eigvalsh(gram(out, 4)).min())}
    for s in (1, 4, 16):
        ok, ratio = smoothing_bound_check(gram(out, s))
        res["kernel"][f"thm38_s{s}"] = {"holds": ok, "max_lhs_over_bound": ratio}

    # B. 선택 (닫힌 식 대 시뮬레이션, 약한 테스트, 오정렬)
    sel = []
    for n, p, m, k, al, be, lam in [
        (5, 0.3, 5, 4, 1.0, 0.0, 0.0),    # 완전한 테스트
        (5, 0.3, 5, 4, 0.7, 0.7, 0.0),    # 쓸모없는 테스트
        (5, 0.3, 5, 4, 0.95, 0.5, 0.0),   # 약한 테스트(거짓 통과 0.5)
        (5, 0.3, 5, 4, 0.95, 0.8, 0.0),   # 아주 약한 테스트
        (5, 0.3, 5, 4, 0.9, 0.3, 0.0),
        (5, 0.3, 5, 4, 0.9, 0.3, 0.2),    # 묶음 20%가 잘못 정렬
        (5, 0.3, 5, 4, 0.9, 0.3, 0.4),
        (5, 0.3, 5, 4, 0.9, 0.3, 0.6),
    ]:
        row = {"n": n, "p": p, "m": m, "k": k, "alpha": al, "beta": be, "lam": lam}
        for mode in ("soft", "hard"):
            row[f"{mode}_exact"] = select_prob(n, p, m, k, al, be, lam, mode)
            row[f"{mode}_mc"] = select_mc(n, p, m, k, al, be, lam, mode, trials=60_000, seed=1)
        sel.append(row)
    res["selection"] = sel
    # 거짓 통과 beta를 훑은 곡선과 소프트-하드 차
    sweep = {"beta": [], "soft": [], "hard": []}
    for be in np.linspace(0.0, 1.0, 11):
        sweep["beta"].append(float(be))
        for mode in ("soft", "hard"):
            sweep[mode].append(select_prob(5, 0.3, 5, 4, 0.9, float(be), 0.0, mode))
    res["selection_beta_sweep"] = sweep
    lam_sweep = {"lam": [], "soft": [], "hard": []}
    for lam in np.linspace(0.0, 1.0, 11):
        lam_sweep["lam"].append(float(lam))
        for mode in ("soft", "hard"):
            lam_sweep[mode].append(select_prob(5, 0.3, 5, 4, 0.9, 0.3, float(lam), mode))
    res["selection_lam_sweep"] = lam_sweep
    # 작은 테스트 예산(묶음 2개 x 2칸)에서 거짓 통과 beta의 영향, 그리고 이득이 사라지는 lam
    small = {"beta": [], "soft": [], "hard": []}
    for be in np.linspace(0.0, 1.0, 11):
        small["beta"].append(float(be))
        for mode in ("soft", "hard"):
            small[mode].append(select_prob(5, 0.3, 2, 2, 0.9, float(be), 0.0, mode))
    res["selection_beta_sweep_small"] = small
    res["lam_break_even"] = {
        f"{mode}_{tag}": lam_break_even(5, 0.3, m, k, 0.9, 0.3, mode)
        for mode in ("soft", "hard") for tag, (m, k) in {"m5k4": (5, 4), "m2k2": (2, 2), "m10k4": (10, 4)}.items()}

    # C. 합의 선택과 오류 상관
    plu = []
    for p in (0.3, 0.4):
        for rho in (0.0, 0.5, 1.0):
            pr = class_probs(p, 6, rho)
            row = {"p": p, "rho": rho}
            for n in (1, 3, 5, 7):
                row[f"n{n}_exact"] = plurality_prob(pr, n)
            row["n7_mc"] = plurality_mc(pr, 7, 80_000, 2)
            plu.append(row)
    res["plurality"] = plu

    # D. Thompson 장난감
    ts = []
    for pi in ([0.8, 0.2], [0.6, 0.4], [0.5, 0.3, 0.2], [0.9, 0.1]):
        s_obs, o_obs = ts_run(pi, rounds=30, feedback="obs", trials=20_000, seed=3)
        s_full, _ = ts_run(pi, rounds=30, feedback="full", trials=20_000, seed=4)
        ts.append({"pi": pi, "collision": collision(pi), "max_pi": float(max(pi)),
                   "round1_exact": ts_round1_exact(pi, 4, 0.5),
                   "obs_success": s_obs.tolist(), "obs_robs": o_obs.tolist(), "full_success": s_full.tolist(),
                   "selection_n10_m10": ambiguous_selection_mc(pi, 10, 10, 60_000, 5),
                   "selection_n40_m40": ambiguous_selection_mc(pi, 40, 40, 30_000, 6)})
    res["thompson"] = ts

    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minimal_impl_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", out_path)
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
