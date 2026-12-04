"""Training Verifiers (Cobbe et al., 2021, arXiv:2110.14168) 최소 구현: 검증기로 후보를 고르는 선택 산술만 다룬다.
모델 추론과 학습은 없다. 입력은 "후보의 정답 여부와 검증기 점수의 분포"이고 출력은 기대 정답률이다.

들어 있는 것
  1. 풀이 파싱: GSM8K 풀이의 단계 수, 계산기 주석 `<<식=값>>`, 최종 답(`####`) (논문 §2, 부록 C)
  2. best-of-N 정확식(연속 점수): 한 문제에서 후보가 확률 p로 맞고, 점수가 정답이면 F1, 오답이면 F0를 따를 때
        acc(N) = N p ∫ f1(s) [p F1(s) + (1-p) F0(s)]^(N-1) ds
     (후보 하나가 맞고 최대 점수일 확률의 N배). 수치 적분이다(격자 위 사다리꼴).
  3. best-of-N 정확식(이산 점수): 레벨 l의 확률이 정답 c_l, 오답 w_l일 때 동점은 무작위로 깬다.
        acc(N) = sum_l (G_{<=l}^N - G_{<l}^N) * p c_l / g_l,   g_l = p c_l + (1-p) w_l
     열거와 정확히 같다(시험).
  4. 단조 정리: 점수 s에서 맞을 사후확률 q(s)가 s에 대해 단조 비감소이면 acc(N)이 N에 대해 비감소다.
     acc(N) = E[max_i q(s_i)] 이기 때문이다. 정점 뒤 하락은 q가 점수 꼭대기에서 꺾일 때(검증기가 속을 때)만 생긴다.
  5. 문항 집합: 문제별 정답 확률 p가 Beta 분포를 따를 때의 평균 곡선, 정답 기저율, 적중 상한 pass@N
  6. 상위 k개 다수결(논문 §5.1, 그림 7b): 점수 순위 상위 k개의 최종 답을 다수결, 동점은 더 높은 순위의 답이 이긴다.
     몬테카를로(시드 고정)와 작은 N의 열거 정확값을 둘 다 둔다.
  7. 통과하면 멈추는 재시도: 이진 검증기(통과/불통과)로 처음 통과한 후보를 받아들이는 규칙의 수락 확률과 거짓 수락 확률
  8. 적합: 그림 7a의 (N, 정확도) 점에 점수 모형의 두 모수(분리도 d, 오답 분산비 r)를 맞춘다.

가정: 후보는 문제 안에서 독립이고 같은 분포다. 점수와 정답 여부는 모형으로 정한다(실제 검증기의 분포는 모른다).
의존성은 표준 라이브러리와 numpy뿐이다(텐서·자동미분이 필요 없어 PyTorch를 쓰지 않았다).
"""
from __future__ import annotations

import itertools
import math
import re
from collections import Counter

import numpy as np

# --------------------------------------------------------------------------------------
# 1. GSM8K 풀이 파싱 (논문 §2, 부록 C)
# --------------------------------------------------------------------------------------
_CALC = re.compile(r"<<([^<>]*)>>")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def split_solution(text: str):
    """풀이를 (단계 줄 목록, 최종 답 문자열)로 나눈다. `####` 줄이 없으면 답은 None."""
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    answer = None
    steps = []
    for ln in lines:
        if ln.lstrip().startswith("####"):
            answer = ln.lstrip()[4:].strip()
        else:
            steps.append(ln)
    return steps, answer


def step_count(text: str) -> int:
    return len(split_solution(text)[0])


def calc_annotations(text: str):
    """계산기 주석 `<<식=값>>`을 (식, 값 문자열) 쌍으로 모은다. `=`가 없으면 건너뛴다."""
    out = []
    for m in _CALC.finditer(text):
        body = m.group(1)
        if "=" in body:
            expr, val = body.rsplit("=", 1)
            out.append((expr, val))
    return out


def final_answer(text: str):
    """`####` 뒤의 수를 float로. 쉼표는 지운다. 없거나 수가 아니면 None."""
    ans = split_solution(text)[1]
    if ans is None:
        return None
    try:
        return float(ans.replace(",", ""))
    except ValueError:
        m = _NUM.search(ans)
        return float(m.group(0).replace(",", "")) if m else None


def eval_annotation(expr: str):
    """주석 식을 계산한다(부록 C의 계산기 흉내). 숫자와 + - * / ( ) . 만 허용한다. 실패하면 None."""
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expr):
        return None
    try:
        return float(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307  (허용 문자만 통과시킨 산술식)
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# 2. best-of-N 정확식 (연속 점수)
# --------------------------------------------------------------------------------------
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def norm_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _check_p(p):
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0, 1]")


def score_grid(d, r, half_width=9.0, n=20001):
    """정규 점수 모형의 격자: 오답 ~ N(0,1), 정답 ~ N(d, r_c^2)이 아니라 아래처럼 둔다.
       오답 점수 ~ N(0, r^2), 정답 점수 ~ N(d, 1). r > 1이면 오답의 꼬리가 더 두껍다(검증기가 속는 경우).
       반환: s 격자, 정답 pdf f1, 정답 cdf F1, 오답 cdf F0."""
    sd_wrong = r
    lo = min(-half_width * sd_wrong, d - half_width)
    hi = max(half_width * sd_wrong, d + half_width)
    s = np.linspace(lo, hi, n)
    f1 = norm_pdf(s - d)
    F1 = norm_cdf(s - d)
    F0 = norm_cdf(s / sd_wrong)
    return s, f1, F1, F0


def best_of_n_gauss(p, N, d, r=1.0, grid=None):
    """한 문제(정답 확률 p)에서 점수 최상위 후보가 맞을 확률. 오답 ~ N(0, r^2), 정답 ~ N(d, 1)."""
    _check_p(p)
    if N < 1:
        raise ValueError("N >= 1")
    s, f1, F1, F0 = grid if grid is not None else score_grid(d, r)
    G = p * F1 + (1.0 - p) * F0
    integrand = N * p * f1 * G ** (N - 1)
    return float(_trapz(integrand, s))


def best_of_n_curve(p, Ns, d, r=1.0):
    grid = score_grid(d, r)
    return [best_of_n_gauss(p, N, d, r, grid) for N in Ns]


def _betacf(a, b, x):
    """정규화 불완전 베타 함수의 연속분수 (Numerical Recipes 방식)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def beta_cdf(x, a, b):
    """정규화 불완전 베타 I_x(a, b) (Beta(a, b)의 누적분포)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def mixture_p_grid(a, b, n=60):
    """Beta(a, b)를 n개 칸으로 나눈 (대표 p, 질량). 칸 경계는 logit 간격이고 질량은 정확한 누적분포 차이,
    대표 p는 칸 안의 조건부 평균(I_x(a+1, b) 차이)이라 평균이 정확히 a/(a+b)다."""
    t = np.linspace(-18.0, 18.0, n - 1)
    inner = 1.0 / (1.0 + np.exp(-t))
    edges = np.concatenate([[0.0], inner, [1.0]])
    F = np.array([beta_cdf(x, a, b) for x in edges])
    Fm = np.array([beta_cdf(x, a + 1.0, b) for x in edges]) * a / (a + b)  # E[p; p<=x]
    mass = np.diff(F)
    mp = np.diff(Fm)
    keep = mass > 1e-15
    return np.clip(mp[keep] / mass[keep], 0.0, 1.0), mass[keep] / mass[keep].sum()


def pass_at_n_nodes(a, b, N, n=400):
    ps, w = mixture_p_grid(a, b, n)
    return float(1.0 - np.sum(w * (1.0 - ps) ** N))


def dataset_best_of_n(Ns, d, r, a, b, n_p=60):
    """문제별 p ~ Beta(a, b)인 문제 집합의 평균 best-of-N 정확도."""
    ps, w = mixture_p_grid(a, b, n_p)
    grid = score_grid(d, r)
    out = []
    for N in Ns:
        out.append(float(sum(wi * best_of_n_gauss(pi, N, d, r, grid) for pi, wi in zip(ps, w))))
    return out


def pass_at_n(a, b, N, n_p=800):
    """적중 상한: p ~ Beta(a, b)에서 후보 N개 중 하나라도 맞을 확률 = 1 - E[(1-p)^N]."""
    return pass_at_n_nodes(a, b, N, n_p)


def beta_for_mean_pass(mean, pass_n, N, lo=0.01, hi=200.0):
    """평균 정답률 mean과 pass@N을 만족하는 Beta(a, b) (a+b를 이분법으로 찾는다)."""
    f = lambda c: pass_at_n(mean * c, (1 - mean) * c, N)
    # c가 작으면 문제가 양극단이라 pass가 낮고, c가 크면 균일하게 쉬워 pass가 높다
    a_, b_ = lo, hi
    for _ in range(80):
        mid = math.sqrt(a_ * b_)
        if f(mid) < pass_n:
            a_ = mid
        else:
            b_ = mid
    c = math.sqrt(a_ * b_)
    return mean * c, (1 - mean) * c


# --------------------------------------------------------------------------------------
# 3. 이산 점수의 정확식과 열거
# --------------------------------------------------------------------------------------
def best_of_n_discrete(p, c, w, N):
    """레벨 l (0이 가장 낮음)의 확률이 정답 c[l], 오답 w[l]. 동점은 무작위. 닫힌 식."""
    _check_p(p)
    c, w = np.asarray(c, float), np.asarray(w, float)
    g = p * c + (1 - p) * w
    cum = np.cumsum(g)
    prev = np.concatenate([[0.0], cum[:-1]])
    out = 0.0
    for l in range(len(g)):
        if g[l] <= 0:
            continue
        out += (cum[l] ** N - prev[l] ** N) * (p * c[l] / g[l])
    return float(out)


def best_of_n_discrete_enum(p, c, w, N):
    """모든 (정답 여부, 레벨) 조합을 열거하고 동점은 같은 최고 레벨 후보 중 균등 선택."""
    L = len(c)
    states = [(ok, l) for ok in (1, 0) for l in range(L)]
    prob = {(1, l): p * c[l] for l in range(L)}
    prob.update({(0, l): (1 - p) * w[l] for l in range(L)})
    total = 0.0
    for combo in itertools.product(states, repeat=N):
        pr = 1.0
        for st in combo:
            pr *= prob[st]
        if pr == 0.0:
            continue
        top = max(l for _, l in combo)
        tied = [ok for ok, l in combo if l == top]
        total += pr * (sum(tied) / len(tied))
    return total


def posterior_correct(p, c, w):
    """레벨별 사후확률 q_l = P(정답 | 레벨 l)."""
    c, w = np.asarray(c, float), np.asarray(w, float)
    g = p * c + (1 - p) * w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(g > 0, p * c / g, 0.0)


def expected_max_posterior(p, c, w, N):
    """E[max_i q(s_i)] (후보 N개). best_of_n_discrete와 같아야 한다(단조 정리의 바탕)."""
    q = posterior_correct(p, c, w)
    g = p * np.asarray(c, float) + (1 - p) * np.asarray(w, float)
    order = np.argsort(q)  # q 오름차순
    qs, gs = q[order], g[order]
    cum = np.cumsum(gs)
    prev = np.concatenate([[0.0], cum[:-1]])
    return float(np.sum(qs * (cum ** N - prev ** N)))


# --------------------------------------------------------------------------------------
# 4. 상위 k개 다수결 (논문 §5.1, 그림 7b)
# --------------------------------------------------------------------------------------
def topk_vote(ranked_answers, k):
    """점수 순으로 정렬된 답 목록(앞이 높음)에서 상위 k개가 투표한다. 동점이면 더 높은 순위에 처음 나온 답."""
    top = list(ranked_answers[:k])
    if not top:
        raise ValueError("no candidates")
    cnt = Counter(top)
    best = max(cnt.values())
    for a in top:  # 앞에서부터: 동점이면 더 높은 순위의 답
        if cnt[a] == best:
            return a


def wrong_answer_probs(n_wrong, rho):
    """오답 n_wrong가지의 확률 비율(기하 감소, 공비 rho). 합이 1."""
    w = np.array([rho ** i for i in range(n_wrong)], float)
    return w / w.sum()


def gauss_levels(d, r, L=200, half_width=6.0):
    """정규 점수 모형(오답 N(0, r^2), 정답 N(d, 1))을 L개 레벨로 나눈 (정답 확률, 오답 확률). 양 끝 레벨은 꼬리를 모은다."""
    lo, hi = min(-half_width * r, d - half_width), max(half_width * r, d + half_width)
    edges = np.concatenate([[-np.inf], np.linspace(lo, hi, L - 1), [np.inf]])
    return np.diff(norm_cdf(edges - d)), np.diff(norm_cdf(edges / r))


def sample_candidates(rng, n_problems, N, p, c, w, n_wrong=4, rho=0.5):
    """이산 점수 모형에서 후보를 뽑는다. 답 0이 정답, 1..n_wrong은 오답.
       반환: (답 배열 [n_problems, N], 레벨 배열). 같은 레벨은 무작위 순서로 정렬된다."""
    L = len(c)
    p = np.asarray(p, float)
    if p.ndim == 1:  # 문제별 p
        p = p.reshape(-1, 1)
    ok = rng.random((n_problems, N)) < p
    lv = np.where(ok, rng.choice(L, size=(n_problems, N), p=np.asarray(c) / np.sum(c)),
                  rng.choice(L, size=(n_problems, N), p=np.asarray(w) / np.sum(w)))
    wa = rng.choice(n_wrong, size=(n_problems, N), p=wrong_answer_probs(n_wrong, rho)) + 1
    ans = np.where(ok, 0, wa)
    return ans, lv


def topk_accuracy_mc(p, c, w, N, ks, n_problems=200000, seed=0, n_wrong=4, rho=0.5):
    """상위 k개 다수결의 정답률(몬테카를로). 반환: {k: 정확도}. 같은 시드면 같은 값."""
    rng = np.random.default_rng(seed)
    ans, lv = sample_candidates(rng, n_problems, N, p, c, w, n_wrong, rho)
    key = lv + rng.random(lv.shape) * 0.5  # 같은 레벨 안에서 무작위 순서 (레벨 간 순서는 유지)
    order = np.argsort(-key, axis=1)
    ranked = np.take_along_axis(ans, order, axis=1)
    out = {}
    for k in ks:
        top = ranked[:, :k]
        # 벡터화: 답 값 0..n_wrong 각각의 표 수
        counts = np.stack([(top == a).sum(axis=1) for a in range(n_wrong + 1)], axis=1)
        mx = counts.max(axis=1)
        # 최대 표 후보 중 가장 높은 순위(앞)에 처음 나온 답
        win = np.full(n_problems, -1)
        for j in range(k):
            a = top[:, j]
            take = (win < 0) & (counts[np.arange(n_problems), a] == mx)
            win = np.where(take, a, win)
        out[k] = float(np.mean(win == 0))
    return out


def topk_accuracy_exact(p, c, w, N, k, n_wrong=2, rho=0.5):
    """작은 N의 열거 정확값(동점 레벨은 모든 순서를 균등하게 평균). N <= 4, 레벨 L <= 3 정도에서 쓴다."""
    L = len(c)
    pw = wrong_answer_probs(n_wrong, rho)
    cand = [(0, l, p * c[l]) for l in range(L)] + [(1 + a, l, (1 - p) * w[l] * pw[a]) for a in range(n_wrong) for l in range(L)]
    total = 0.0
    perms = list(itertools.permutations(range(N)))
    for combo in itertools.product(cand, repeat=N):
        pr = 1.0
        for _, _, q in combo:
            pr *= q
        if pr == 0.0:
            continue
        hit = 0.0
        for perm in perms:  # perm: 동점일 때의 무작위 순서(앞이 우선)
            idx = sorted(range(N), key=lambda i: (-combo[i][1], perm.index(i)))
            ranked = [combo[i][0] for i in idx]
            hit += 1.0 if topk_vote(ranked, k) == 0 else 0.0
        total += pr * hit / len(perms)
    return total


# --------------------------------------------------------------------------------------
# 5. 통과하면 멈추는 재시도 (이진 검증기)
# --------------------------------------------------------------------------------------
def first_pass_outcomes(p, sens, fpr, N):
    """후보가 확률 p로 맞고, 맞는 후보는 확률 sens로, 틀린 후보는 확률 fpr로 검증기를 통과한다.
    후보를 차례로 뽑아 처음 통과한 것을 받아들이고 N개까지 통과가 없으면 거절한다.
    반환: (수락 확률, 맞는 것을 수락할 확률, 틀린 것을 수락할 확률).
      수락 = 1 - (1-pi)^N,  pi = p sens + (1-p) fpr,  정밀도 = p sens / pi
      틀린 것을 수락 = (1 - 정밀도) x 수락 → N이 커져도 (1 - 정밀도)에서 더 줄지 않고 수락만 늘어난다."""
    _check_p(p)
    pi = p * sens + (1 - p) * fpr
    acc = 1.0 - (1.0 - pi) ** N
    if pi == 0.0:
        return 0.0, 0.0, 0.0
    prec = p * sens / pi
    return acc, acc * prec, acc * (1.0 - prec)


def first_pass_enum(p, sens, fpr, N):
    """열거: 후보마다 (맞음 여부, 통과 여부) 네 가지 조합, 처음 통과한 후보를 수락."""
    cells = {(1, 1): p * sens, (1, 0): p * (1 - sens), (0, 1): (1 - p) * fpr, (0, 0): (1 - p) * (1 - fpr)}
    acc = good = bad = 0.0
    for combo in itertools.product(cells, repeat=N):
        pr = 1.0
        for c in combo:
            pr *= cells[c]
        first = next((c for c in combo if c[1] == 1), None)
        if first is None:
            continue
        acc += pr
        good += pr * first[0]
        bad += pr * (1 - first[0])
    return acc, good, bad


# --------------------------------------------------------------------------------------
# 6. 그림 7a에 모수 맞추기
# --------------------------------------------------------------------------------------
def fit_score_model(Ns, acc, a, b, d_grid, r_grid):
    """주어진 Beta(a, b)에서 (d, r) 격자 최소제곱. acc는 0-1 단위. 반환: (d, r, rmse, 곡선)."""
    best = None
    for r in r_grid:
        for d in d_grid:
            cur = dataset_best_of_n(Ns, d, r, a, b, n_p=24)
            err = float(np.sqrt(np.mean((np.array(cur) - np.array(acc)) ** 2)))
            if best is None or err < best[2]:
                best = (d, r, err, cur)
    return best


def argmax_N(Ns, curve):
    i = int(np.argmax(curve))
    return Ns[i], curve[i]
