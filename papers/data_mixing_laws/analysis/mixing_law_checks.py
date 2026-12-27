"""Data Mixing Laws(arXiv:2403.16952) 재계산과 검산. 학습·표본 추출 없이 저자 공개 손실 파일(repo/data)로 계산한다.

섹션
  S1 두 도메인 식 6: 5개 혼합·3개 계수의 적합도와 같은 점 수의 다른 곡선과 비교(LOO)
  S2 표 1(세 도메인): 'random' 행 정확 재현, M1-M4 재적합, M4의 식별 불가 방향, 노트북이 실제로 적합한 곱 꼴
  S3 다섯 도메인 식 8: 공개 MLP 가중치(K=1..30)를 26개 혼합에 평가해 훈련·평가 분리 여부 점검
  S4 RedPajama 중첩 파이프라인: 크기 법칙·스텝 법칙 외삽을 실제 손실로 검사, 1B 100k 예측 대 관측, 0.73·1.48의 산술
  S5 계산 비용: 논문 부록 F.3의 '1/5-1/50' 대 실제 설정
  S6 혼합 비율 사실: 최적 혼합의 도메인별 기여, 기준 혼합 실행값 대 표 값, 그림 9 대 그림 8 차이
  S7 지속 사전학습(그림 10): 4점 적합으로 예측한 임계 Pile 비율과 실제 실행
  S8 부록 C: 20개 혼합의 규모 간 순위 일치(스피어만, 최장 공통 부분수열)

실행(논문 폴더에서): OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 analysis/mixing_law_checks.py
필요: numpy, scipy. repo/(저자 저장소)와 data/mix5mlp.json(export_mlp.py), analysis/fig9_reads.json(read_fig9.py).
결과: analysis/mixing_law_checks_results.json. 공개 가능한 파생 지표만 담는다(원 손실 값은 담지 않음).
"""
import collections
import itertools
import json
import random
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = ROOT / "repo" / "data"
VW = json.loads((ROOT / "repo" / "pipeline" / "valid_weight.json").read_text())
OUT = {}


# ---------------------------------------------------------------- 공통
def load(path):
    """파일의 (모델 경로, 검증 파일, 손실) 줄을 run -> step -> 하위도메인 -> 손실로 읽는다(파일 순서 유지)."""
    d = collections.OrderedDict()
    for line in open(path):
        p, dm, loss = line.split()
        parts = p.strip("/").split("/")
        step = parts[-1]
        step = int(step) if step.isdigit() else step
        d.setdefault(parts[-2], collections.OrderedDict()).setdefault(step, {})[
            dm.split("/")[-1].split(".")[-2]] = float(loss)
    return d


def ratio_of(run):
    return "-".join(run.split("-")[1:])


def vec(r):
    return np.array([float(v) for v in r.split("-")])


SEMANTIC = {  # 노트북 mix_5_domains와 논문 그림 4·7의 5개 거친 도메인
    "academic": ["ArXiv", "PubMed_Abstracts", "PhilPapers", "NIH_ExPorter", "FreeLaw", "USPTO_Backgrounds", "PubMed_Central"],
    "prose": ["PG19", "Books3", "BookCorpus2"],
    "dialogue": ["Ubuntu_IRC", "OpenSubtitles", "EuroParl", "Enron_Emails", "HackerNews", "YoutubeSubtitles"],
    "symbolic": ["DM_Mathematics", "Github"],
    "internet": ["Pile-CC", "OpenWebText2", "StackExchange", "Wikipedia_en"],
}
SUBSET = {  # pipeline/utils.py가 실제로 쓰는 5개 묶음(의미 없는 부분집합)
    "subset_0": ["Github", "PubMed_Abstracts", "OpenWebText2", "EuroParl"],
    "subset_1": ["Pile-CC", "DM_Mathematics", "Wikipedia_en", "ArXiv", "USPTO_Backgrounds"],
    "subset_2": ["HackerNews", "PG19", "PubMed_Central", "Ubuntu_IRC"],
    "subset_3": ["PhilPapers", "FreeLaw", "OpenSubtitles", "NIH_ExPorter", "BookCorpus2"],
    "subset_4": ["StackExchange", "Books3", "YoutubeSubtitles", "Enron_Emails"],
}


def gweights(groups):
    return {g: sum(VW[s] for s in subs) for g, subs in groups.items()}


def glosses(sub, groups):
    """하위도메인 손실 dict -> 묶음 손실 dict(검증 가중 평균), 전체 손실(가중 합)."""
    out = {}
    for g, subs in groups.items():
        w = sum(VW[s] for s in subs)
        out[g] = sum(sub[s] * VW[s] for s in subs) / w
    full = sum(sub[s] * VW[s] for s in VW)
    return out, full


def vp_exp(x, y, tgrid):
    """y = c + k*exp(t*x): t에 대해 격자+정련, (c,k)는 최소제곱(변수 소거). 반환 (t, c, k)."""
    def sse(t):
        A = np.c_[np.ones(len(x)), np.exp(t * x)]
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        return float(np.sum((A @ coef - y) ** 2)), coef
    best = min(((sse(t)[0], t) for t in tgrid))
    r = minimize_scalar(lambda t: sse(t)[0], bracket=(best[1] - 0.2, best[1], best[1] + 0.2), tol=1e-12)
    t = r.x if r.fun <= best[0] else best[1]
    return t, *sse(t)[1]


# ---------------------------------------------------------------- S1 두 도메인
def s1():
    res = []
    for size in ("70M", "160M"):
        d = load(D / "2Mix" / f"{size}.txt")
        runs = list(d)
        r1 = np.array([vec(ratio_of(r))[0] for r in runs])  # Github 비율
        order = np.argsort(r1)
        for dom, xs in (("Github", r1), ("Pile-CC", 1 - r1)):   # Pile-CC 비율 = 1 - Github
            xs = xs[order]
            for step in (10000, 20000, 30000):
                y = np.array([d[runs[i]][step][dom] for i in order])
                t, c, k = vp_exp(xs, y, np.linspace(-12, 12, 481))
                fit = c + k * np.exp(t * xs)
                mae_in = float(np.mean(np.abs(fit - y)))
                logr = np.log(np.maximum(y - c, 1e-9))
                r2 = float(np.corrcoef(xs, logr)[0, 1] ** 2)
                loo = {"exp(3계수)": [], "2차식(3계수)": [], "직선(2계수)": []}
                for i in range(5):
                    m = np.arange(5) != i
                    try:
                        t_, c_, k_ = vp_exp(xs[m], y[m], np.linspace(-12, 12, 481))
                        loo["exp(3계수)"].append(abs(c_ + k_ * np.exp(t_ * xs[i]) - y[i]))
                    except Exception:
                        loo["exp(3계수)"].append(np.nan)
                    loo["2차식(3계수)"].append(abs(np.polyval(np.polyfit(xs[m], y[m], 2), xs[i]) - y[i]))
                    loo["직선(2계수)"].append(abs(np.polyval(np.polyfit(xs[m], y[m], 1), xs[i]) - y[i]))
                res.append({"모델": size, "검증 도메인": dom, "스텝": step, "혼합 수": 5, "t": round(t, 3), "c": round(c, 4),
                            "k": round(k, 4), "표본내 MAE": round(mae_in, 5), "log(L-c) 직선 R2": round(r2, 5),
                            "LOO MAE": {a: round(float(np.nanmean(b)), 5) for a, b in loo.items()}})
    return res


# ---------------------------------------------------------------- S2 표 1
def m1(p, x): return np.exp(p[0]) + np.exp(p[1:4][None, :] + p[4:7][None, :] * x).sum(1)
def m2(p, x): return np.exp(p[0]) + np.exp(p[1]) * np.exp(p[2:5][None, :] * x).sum(1)
def m3(p, x): return np.exp(p[0]) + np.exp(p[1]) * np.exp(np.prod(p[2:5][None, :] * x, axis=1))
def m4(p, x): return np.exp(p[0]) + np.exp(p[1] + x @ p[2:5])
def mprod(p, x):  # 노트북 law_2: c0 + prod_j (c_j + k_j exp(t_j r_j))
    r = np.ones(len(x))
    for i in range(3):
        r = r * (np.exp(p[1 + 3 * i]) + np.exp(p[2 + 3 * i] + p[3 + 3 * i] * x[:, i]))
    return r + p[0]


def multistart(f, x, y, inits):
    best = None
    for p0 in inits:
        try:
            r = least_squares(lambda p: f(p, x) - y, p0, loss="huber", f_scale=0.03, max_nfev=300)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def s2():
    d = load(D / "3Mix" / "410M.txt")
    keys = [ratio_of(r) for r in d]
    data = {ratio_of(r): d[r] for r in d}
    random.seed(1024)                                   # 노트북과 같은 분할
    val = random.sample(keys, len(keys) // 4)
    tr = [k for k in keys if k not in val]
    X = lambda ks: np.array([vec(k) for k in ks])
    xtr, xv = X(tr), X(val)
    step = 60000
    out = {"혼합 수": len(keys), "학습": len(tr), "평가": len(val), "스텝": step, "열 순서": "Github-Books3-Pile-CC(노트북 그림 라벨)"}
    # 3개 도메인 평가 손실 열은 파일에 Github, Books3, Pile-CC
    rows = {}
    for dom in ("Github", "Pile-CC", "Books3"):
        ytr = np.array([data[k][step][dom] for k in tr])
        yv = np.array([data[k][step][dom] for k in val])
        rnd = lambda ref, ys: float(np.mean(np.abs((ref.max() + ref.min()) / 2 - ys)))
        row = {"random": [round(rnd(ytr, ytr), 4), round(rnd(ytr, yv), 4)]}
        ls = [np.log(ytr.min() * f) for f in (0.3, 0.6, 0.9)]
        ini = {
            "M1": [[lc, lk, lk, lk, t, t2, t] for lc in ls for lk in (-2, 0) for t in (-3, 0, 3) for t2 in (-3, 0, 3)],
            "M2": [[lc, lk, *t] for lc in ls for lk in (-3, -1.5, 0, 1) for t in itertools.product((-3, 0, 3), repeat=3)],
            "M3": [[lc, lk, *t] for lc in ls for lk in (-3, -1.5, 0, 1) for t in itertools.product((-6, -2, 2, 6), repeat=3)],
        }
        for name, f in (("M1", m1), ("M2", m2), ("M3", m3)):
            r = multistart(f, xtr, ytr, ini[name])
            row[name] = [round(float(np.mean(np.abs(f(r.x, xtr) - ytr))), 4), round(float(np.mean(np.abs(f(r.x, xv) - yv))), 4)]
        # M4: 단체(합 1) 위에서 t 전체에 상수를 더하고 k를 줄여도 같은 함수 -> t_3=0으로 고정하면 비선형 매개변수 2개. 격자 전수+정련
        def sse(t):
            b = np.exp(xtr[:, 0] * t[0] + xtr[:, 1] * t[1])
            A = np.c_[np.ones(len(xtr)), b]
            coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
            return float(np.sum((A @ coef - ytr) ** 2)), coef
        g = np.linspace(-25, 25, 101)
        b0 = min((sse((a, b))[0], (a, b)) for a in g for b in g)[1]
        rr = minimize(lambda t: sse(t)[0], b0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-13, maxiter=5000))
        t, (c, k) = rr.x, sse(rr.x)[1]
        p4 = lambda x: c + k * np.exp(x[:, 0] * t[0] + x[:, 1] * t[1])
        row["M4(최소제곱 전역 최적)"] = [round(float(np.mean(np.abs(p4(xtr) - ytr))), 4), round(float(np.mean(np.abs(p4(xv) - yv))), 4)]
        # M4를 Huber(delta 0.03) 다중시작으로도 적합(논문 코드의 손실). t_3=0으로 고정(식별 불가 방향 제거)
        m4g = lambda p, x: m4(np.r_[p, 0.0], x)
        ini4 = [[lc, lk, t1, t2] for lc in ls for lk in (-4, -2, 0, 1) for t1 in (-9, -3, 0, 3, 9) for t2 in (-9, -3, 0, 3, 9)]
        r4 = multistart(m4g, xtr, ytr, ini4)
        row["M4(Huber 다중시작)"] = [round(float(np.mean(np.abs(m4g(r4.x, xtr) - ytr))), 4), round(float(np.mean(np.abs(m4g(r4.x, xv) - yv))), 4)]
        # 곱 꼴(노트북이 실제로 적합하는 10계수 식)
        fac = [(lc, lk, t) for lc in (-3, 0) for lk in (-4, -1) for t in (-3, 3)]
        inits = [[np.log(ytr.min() * 0.5)] + [v for f_ in combo for v in f_] for combo in itertools.product(fac, repeat=3)]
        r = multistart(mprod, xtr, ytr, inits)
        row["곱 꼴(노트북 law_2, 10계수)"] = [round(float(np.mean(np.abs(mprod(r.x, xtr) - ytr))), 4),
                                        round(float(np.mean(np.abs(mprod(r.x, xv) - yv))), 4)]
        # LOO(32개): M4 전역 최적 방식
        yall = np.array([data[k][step][dom] for k in keys]); xall = X(keys)
        errs = []
        for i in range(len(keys)):
            m = np.arange(len(keys)) != i
            def sse2(t):
                b = np.exp(xall[m, 0] * t[0] + xall[m, 1] * t[1])
                A = np.c_[np.ones(m.sum()), b]
                co = np.linalg.lstsq(A, yall[m], rcond=None)[0]
                return float(np.sum((A @ co - yall[m]) ** 2)), co
            g2 = np.linspace(-25, 25, 51)
            b2 = min((sse2((a, b))[0], (a, b)) for a in g2 for b in g2)[1]
            r2 = minimize(lambda t_: sse2(t_)[0], b2, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-12, maxiter=2000))
            co = sse2(r2.x)[1]
            errs.append(abs(co[0] + co[1] * np.exp(xall[i, 0] * r2.x[0] + xall[i, 1] * r2.x[1]) - yall[i]))
        row["M4 LOO MAE(32점)"] = round(float(np.mean(errs)), 4)
        row["평가 손실 범위"] = [round(float(yall.min()), 3), round(float(yall.max()), 3)]
        rows[dom] = row
    out["표 1 재계산 [학습 MAE, 평가 MAE]"] = rows
    out["논문 표 1"] = {"random": {"Github": [0.8895, 0.8758], "Books3": [0.1291, 0.1331], "Pile-CC": [0.0768, 0.1045]},
                      "M1": {"Github": [0.0292, 0.0312], "Books3": [0.0082, 0.0121], "Pile-CC": [0.0045, 0.0050]},
                      "M2": {"Github": [0.1558, 0.3327], "Books3": [0.0114, 0.0119], "Pile-CC": [0.0072, 0.0083]},
                      "M3": {"Github": [0.3389, 0.2177], "Books3": [0.0914, 0.0465], "Pile-CC": [0.0746, 0.0947]},
                      "M4": {"Github": [0.0298, 0.0365], "Books3": [0.0062, 0.0074], "Pile-CC": [0.0036, 0.0078]}}
    out["노트북 출력(mix_3_domains.ipynb, law_2)"] = {"Github": [0.0302, 0.0375], "Books3": [0.0061, 0.0071], "Pile-CC": [0.0034, 0.0068]}
    # 식별 불가 방향
    t0 = np.array([1.3, -0.7, 2.1]); k0 = 0.4
    a = 3.7
    xs = np.array([vec(k) for k in keys])
    f_a = np.exp(np.log(k0) + xs @ t0)
    f_b = np.exp(np.log(k0) - a + xs @ (t0 + a))
    out["M4 식별 불가: 모든 t_j에 a를 더하고 ln k에서 a를 빼도 단체 위에서 같은 함수(최대 절대 차이)"] = float(np.max(np.abs(f_a - f_b)))
    out["유효 계수 수(M4)"] = {"논문 표기 M+2": 5, "유효 M+1": 4}
    zero_cnt = sum(1 for k in keys if any(v == 0 for v in vec(k)))
    out["M3(곱 꼴)에서 비율이 0인 칸이 하나라도 있는 혼합 수(함수값이 c+k로 상수)"] = [zero_cnt, len(keys)]
    out["표본 수 대 계수(학습 24점)"] = {"M1": [24, 7], "M2": [24, 5], "M3": [24, 5], "M4 유효": [24, 4], "곱 꼴": [24, 10]}
    return out


# ---------------------------------------------------------------- S3 다섯 도메인
def mlp_forward(w, X):
    W, b = np.array(w["in_linear.weight"]), np.array(w["in_linear.bias"])
    h = np.exp(X @ W.T + b)
    o = np.array(w["out_linear.weight"])[0]
    sm = np.exp(o - o.max()); sm /= sm.sum()
    return h @ sm + np.array(w["out_linear.bias"])[0]


def s3():
    d = load(D / "5Mix" / "70M.txt")
    keys = [ratio_of(r) for r in d]
    data = {ratio_of(r): d[r] for r in d}
    step = 30000
    y, y5 = [], []
    for k in keys:
        g, full = glosses(data[k][step], SEMANTIC)
        y.append(full); y5.append([g[n] for n in SEMANTIC])
    y, y5 = np.array(y), np.array(y5)
    X = np.array([vec(k) for k in keys])
    W = json.loads((ROOT / "data" / "mix5mlp.json").read_text())
    out = {"70M 30k 혼합 수": len(keys)}
    rows = {}
    for K in ("1", "2", "3", "5", "10", "20", "30"):
        e = np.abs(mlp_forward(W[K], X) - y)
        es = np.sort(e)
        rows[K] = {"전체 26개 평균": round(float(e.mean()), 5), "최댓값": round(float(e.max()), 5),
                   "작은 20개 평균": round(float(es[:20].mean()), 5), "큰 6개 평균": round(float(es[-6:].mean()), 5),
                   "계수 수": int(np.array(W[K]["in_linear.weight"]).size + np.array(W[K]["in_linear.bias"]).size
                              + np.array(W[K]["out_linear.weight"]).size + np.array(W[K]["out_linear.bias"]).size)}
    out["공개 MLP(mix5mlp.pt)를 26개 혼합 전체에 평가한 절대 오차"] = rows
    out["노트북 출력(평가 6개로 보고)"] = {"explicit": 0.0086, "K=1": 0.0268, "K=3": 0.0104, "K=5": 0.00268, "K=10": 0.00240, "K=30": 0.00199}
    out["노트북 분할 재현 가능성"] = "ratios=list(OBSERVED_LOSSES[...])의 순서가 set(f.readlines()) 반복 순서(문자열 해시 무작위화)에 따라 실행마다 달라 평가 6개를 복원할 수 없음"
    # 명시적 M4(식 7)를 5개 도메인 각각에 적합: 26점 전체 적합 대 20/6 분할(정렬 순서 앞 20개 학습, 뒤 6개 평가)
    def fit_m4(Xt, yt, nstart=81):
        best = None
        grid = list(itertools.product((-6, 0, 6), repeat=4))[:nstart]
        def res(tt):
            t = np.r_[tt, 0.0]
            A = np.c_[np.ones(len(Xt)), np.exp(Xt @ t)]
            co = np.linalg.lstsq(A, yt, rcond=None)[0]
            return A @ co - yt
        for g in grid:
            try:
                r = least_squares(res, np.array(g, float), max_nfev=200)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        t = np.r_[best.x, 0.0]
        co = np.linalg.lstsq(np.c_[np.ones(len(Xt)), np.exp(Xt @ t)], yt, rcond=None)[0]
        return t, co
    order = np.argsort(keys)
    tr_i, ev_i = order[:20], order[20:]
    w5 = np.array([sum(VW[s] for s in SEMANTIC[n]) for n in SEMANTIC])
    for tag, tri in (("26점 전체로 적합", np.arange(len(keys))), ("정렬 앞 20개로 적합", tr_i)):
        pred = np.zeros(len(keys))
        for j in range(5):
            t, co = fit_m4(X[tri], y5[tri, j])
            pred += w5[j] * (co[0] + co[1] * np.exp(X @ t))
        e = np.abs(pred - y)
        out[f"명시적 식 8(식 7 x5): {tag}"] = {"학습점 평균 오차": round(float(e[tri].mean()), 5),
                                        "나머지 6개 평균 오차": round(float(e[ev_i].mean()), 5) if tag.startswith("정렬") else None,
                                        "전체 평균": round(float(e.mean()), 5)}
    out["계수 수"] = {"명시적 5x(c,k,t1..t5)": 35, "유효": 30, "암시적 K=30,M=5": 5 * 30 + 30 + 30 + 1, "학습 혼합 수(노트북)": 20}
    return out


# ---------------------------------------------------------------- S4 RedPajama 중첩 파이프라인
NONEMB = {"70M": 18915328, "160M": 85056000, "305M": 201541632, "410M": 302311424, "1B": 805736448}


def shared_alpha(x, Y, lo=0.05, hi=3.0):
    """Y[i] = c_i + A_i * x**(-alpha), alpha 공유. alpha 격자+정련, (c_i,A_i)는 곡선별 최소제곱."""
    def sse(a):
        u = x ** (-a)
        uc = u - u.mean()
        A = ((Y - Y.mean(1, keepdims=True)) @ uc) / (uc @ uc)
        c = Y.mean(1) - A * u.mean()
        return float(np.sum((c[:, None] + A[:, None] * u[None, :] - Y) ** 2)), c, A
    g = np.linspace(lo, hi, 600)
    a0 = g[int(np.argmin([sse(a)[0] for a in g]))]
    r = minimize_scalar(lambda a: sse(a)[0], bounds=(max(lo, a0 - 0.01), a0 + 0.01), method="bounded", options=dict(xatol=1e-9))
    a = r.x
    return a, *sse(a)[1:]


def single_powerlaw(x, y, lo=0.02, hi=4.0):
    a, c, A = shared_alpha(x, y[None, :], lo, hi)
    return a, float(c[0]), float(A[0])


def s4():
    out = {}
    sizes = ["70M", "160M", "305M", "410M"]
    runs = {s: load(D / "RedPajama" / f"{s}.txt") for s in sizes + ["1B"]}
    byratio = {s: {ratio_of(r): v for r, v in runs[s].items()} for s in runs}
    fit_ratios = [l.strip() for l in (D / "RedPajama" / "proportions.txt").read_text().split("\n") if l.strip()]
    out["적합 혼합 수(proportions.txt)"] = len(fit_ratios)
    w5 = gweights(SUBSET)
    wv = np.array([w5[g] for g in SUBSET])

    def gl(s, r, step):
        g, full = glosses(byratio[s][r][step], SUBSET)
        return np.array([g[n] for n in SUBSET]), full

    # (a) 크기 법칙: 70M,160M,305M -> 410M, 30k 스텝, 20개 혼합 x 5묶음 곡선, alpha 공유(코드 tie_alpha=all)
    step = 30000
    Y = np.array([[gl(s, r, step)[0][j] for s in sizes] for r in fit_ratios for j in range(5)])  # (100,4)
    x = np.array([NONEMB[s] / 1e6 for s in sizes])
    a, c, A = shared_alpha(x[:3], Y[:, :3])
    pred410 = c + A * x[3] ** (-a)
    e_g = np.abs(pred410 - Y[:, 3])
    pred_full = (pred410.reshape(20, 5) * wv).sum(1)
    obs_full = (Y[:, 3].reshape(20, 5) * wv).sum(1)
    out["(a) 크기 법칙 70M/160M/305M -> 410M(30k)"] = {
        "alpha": round(float(a), 4), "곡선 수": 100, "매개변수 수": 201, "적합 점": 300,
        "묶음 손실 MAE": round(float(e_g.mean()), 5), "전체 손실 MAE": round(float(np.abs(pred_full - obs_full).mean()), 5),
        "전체 손실 최대 오차": round(float(np.abs(pred_full - obs_full).max()), 5),
        "부호(예측-관측) 평균": round(float((pred_full - obs_full).mean()), 5), "외삽 배율(N)": round(x[3] / x[2], 2)}
    # 자유 alpha(곡선별 3계수, 3점이면 정확히 결정) 대 공유 alpha: 공유가 제약이므로 오차 비교
    # (b) 크기 법칙 4개 -> 1B, 20k 스텝, 1B 관측이 있는 두 혼합(id 5, id 8)
    step = 20000
    Yb = np.array([[gl(s, r, step)[0][j] for s in sizes] for r in fit_ratios for j in range(5)])
    a2, c2, A2 = shared_alpha(x, Yb)
    n1 = NONEMB["1B"] / 1e6
    pred1b = (c2 + A2 * n1 ** (-a2)).reshape(20, 5)
    chk = {}
    for rid, r in (("id5", "0.125-0.125-0.140625-0.125-0.1875-0.125-0.171875"), ("id8", "0.25-0.125-0.140625-0.125-0.1875-0.125-0.046875")):
        if r in byratio["1B"] and step in byratio["1B"][r]:
            ob = glosses(byratio["1B"][r][step], SUBSET)[1]
            pr = float((pred1b[fit_ratios.index(r)] * wv).sum())
            chk[rid] = {"관측(1B,20k)": round(ob, 4), "예측": round(pr, 4), "오차": round(pr - ob, 4)}
    out["(b) 크기 법칙 4개 -> 1B(20k): 실제 1B 관측과 비교"] = {"alpha": round(float(a2), 4), **chk,
                                                      "외삽 배율(N)": round(n1 / x[3], 2), "논문 F.3의 주장": "70배 크기 외삽(1B 이하 모델로 7.25B 예측)"}
    # (c) 스텝 법칙 외삽: 10k-30k(또는 40k)로 적합해 100k 관측과 비교
    def steps_of(v): return sorted(s for s in v if isinstance(s, int) and len(v[s]) == 22)
    cs = {}
    for tag, s, r, hi in (("70M 기준 혼합", "70M", "0.66796875-0.168375-0.046875-0.04296875-0.04296875-0.02734375-0.0234375", 30000),
                          ("160M 기준 혼합", "160M", "0.66796875-0.168375-0.046875-0.04296875-0.04296875-0.02734375-0.0234375", 30000),
                          ("1B 기준 혼합", "1B", "0.66796875-0.168375-0.046875-0.04296875-0.04296875-0.02734375-0.0234375", 40000),
                          ("1B 최적 혼합", "1B", "0.125-0.25-0.140625-0.25-0.09375-0.125-0.01562", 40000)):
        v = byratio[s][r]
        st = [q for q in steps_of(v) if 10000 <= q <= hi]
        yv = np.array([glosses(v[q], SUBSET)[1] for q in st])
        xs = np.array(st, float) / 1e3
        aa, c0, A0 = single_powerlaw(xs, yv)
        pr = c0 + A0 * 100.0 ** (-aa)
        ob = glosses(v[100000], SUBSET)[1]
        resid = yv - (c0 + A0 * xs ** (-aa))
        cs[tag] = {"적합 스텝": f"10k-{hi // 1000}k", "점 수": len(st), "alpha": round(aa, 3), "E": round(c0, 4),
                   "100k 예측": round(pr, 4), "100k 관측": round(ob, 4), "오차": round(pr - ob, 4),
                   "외삽 배율(스텝)": round(100000 / hi, 2), "적합 잔차 표준편차": round(float(resid.std(ddof=3)), 5)}
    out["(c) 스텝 법칙 외삽(전체 손실 단일 곡선, 10k부터)"] = cs
    out["(c) 논문 부록 D.2 주장"] = "30k 이내로 적합해 100k까지 외삽, 평균 절대 오차 0.02(검증 도메인 5개+전체, 혼합 3개)"
    # (d) 1B 기본·최적 곡선: 0.73, 1.48의 산술
    dflt = byratio["1B"]["0.66796875-0.168375-0.046875-0.04296875-0.04296875-0.02734375-0.0234375"]
    opt = byratio["1B"]["0.125-0.25-0.140625-0.25-0.09375-0.125-0.01562"]
    cd = {}
    for lo_step in (10000, 20000):
        sd = [q for q in steps_of(dflt) if q >= lo_step]
        so = [q for q in steps_of(opt) if q >= lo_step]
        yd = np.array([glosses(dflt[q], SUBSET)[1] for q in sd]); yo = np.array([glosses(opt[q], SUBSET)[1] for q in so])
        ad, cd_, Ad = single_powerlaw(np.array(sd, float) / 1e3, yd)
        ao, co_, Ao = single_powerlaw(np.array(so, float) / 1e3, yo)
        Ld, Lo = glosses(dflt[100000], SUBSET)[1], glosses(opt[100000], SUBSET)[1]
        s73 = (Ao / (Ld - co_)) ** (1 / ao) if Ld > co_ else float("nan")           # 최적이 기본의 100k 손실에 닿는 k스텝
        s148 = (Ad / (Lo - cd_)) ** (1 / ad) if Lo > cd_ else float("nan")           # 기본이 최적의 100k 손실에 닿는 k스텝
        cd[f"적합 시작 {lo_step // 1000}k"] = {"기본 점 수": len(sd), "최적 점 수": len(so), "기본 alpha,E": [round(ad, 3), round(cd_, 3)],
                                         "최적 alpha,E": [round(ao, 3), round(co_, 3)],
                                         "최적이 기본 100k 손실에 닿는 스텝(k)": round(float(s73), 1), "그 비율(논문 0.73)": round(float(s73) / 100, 3),
                                         "기본이 최적 100k 손실에 닿는 스텝(k)": round(float(s148), 1), "그 비율(논문 1.48)": round(float(s148) / 100, 3)}
    out["(d) 0.73·1.48 재계산(1B 관측 곡선 거듭제곱 적합)"] = cd
    common = [q for q in steps_of(dflt) if q in steps_of(opt)]
    out["(d) 1B 같은 스텝에서 기본-최적 손실 차"] = {str(q): round(glosses(dflt[q], SUBSET)[1] - glosses(opt[q], SUBSET)[1], 4) for q in common}
    out["(d) 두 비율이 한 곡선의 시간 배율이면 곱이 1"] = {"논문 0.73 x 1.48의 역수": round(1 / 1.48, 3), "논문 0.73": 0.73, "0.73x1.48": round(0.73 * 1.48, 3)}
    # (e) 공개 예측 파일(RPJ.predictions.json): [예측, 관측]의 관측이 1B 실제 손실과 같은지, 오차와 개선 분해
    pj = json.loads((D / "RPJ.predictions.json").read_text())
    ratios2 = {"default": "0.66796875-0.168375-0.046875-0.04296875-0.04296875-0.02734375-0.0234375",
               "optimized": "0.125-0.25-0.140625-0.25-0.09375-0.125-0.01562"}
    ee = {}
    for nm, r in ratios2.items():
        g, full = glosses(byratio["1B"][r][100000], SEMANTIC)
        for dom in list(SEMANTIC) + ["full"]:
            pred, obs = pj[dom][r]["100000"]
            mine = full if dom == "full" else g[dom]
            ee[f"{nm}/{dom}"] = {"예측": round(pred, 4), "관측(파일)": round(obs, 4), "관측(1B.txt 재계산)": round(mine, 4),
                                 "파일 관측과 재계산 차": round(abs(obs - mine), 6), "예측-관측": round(pred - obs, 4)}
    out["(e) 1B 100k 예측 대 관측"] = ee
    gw = gweights(SEMANTIC)
    imp = {}
    for dom in SEMANTIC:
        dd = pj[dom][ratios2["default"]]["100000"][1]; oo = pj[dom][ratios2["optimized"]]["100000"][1]
        imp[dom] = {"검증 가중치": round(gw[dom], 4), "기본-최적(관측)": round(dd - oo, 4), "가중 기여": round(gw[dom] * (dd - oo), 4),
                    "예측된 기본-최적": round(pj[dom][ratios2["default"]]["100000"][0] - pj[dom][ratios2["optimized"]]["100000"][0], 4)}
    dfull = pj["full"][ratios2["default"]]["100000"]; ofull = pj["full"][ratios2["optimized"]]["100000"]
    imp["전체"] = {"기본-최적(관측)": round(dfull[1] - ofull[1], 4), "기본-최적(예측)": round(dfull[0] - ofull[0], 4),
                 "예측 개선 / 관측 개선": round((dfull[0] - ofull[0]) / (dfull[1] - ofull[1]), 2)}
    out["(e) 개선 분해(5개 거친 도메인, 관측)"] = imp
    return out


# ---------------------------------------------------------------- S5 비용
def s5():
    flops_per_tok = {"70M": 6 * (6 * 512**2 + 4096 * 512), "160M": 12 * (6 * 768**2 + 4096 * 768),
                     "305M": 16 * (6 * 1024**2 + 4096 * 1024), "410M": 24 * (6 * 1024**2 + 4096 * 1024),
                     "1B": 16 * (6 * 2048**2 + 4096 * 2048)}     # pipeline/utils.py MODEL_FLOPS(층 x (6d^2+4096d), 상대값)
    hours = {"70M": 3.5, "160M": 8, "305M": 16, "410M": 21}   # 부록 D.1: 8xA100, 30B 토큰
    n_mix, n_sel = 20, 40
    fixed = {}
    # 1B 100k 한 번 = 100k 스텝, 소형 한 번 = 30k 스텝(둘 다 배치 1M 토큰)
    by_N = n_mix * sum(30 * NONEMB[s] for s in ["70M", "160M", "305M", "410M"]) / (100 * NONEMB["1B"])
    by_F = n_mix * sum(30 * flops_per_tok[s] for s in ["70M", "160M", "305M", "410M"]) / (100 * flops_per_tok["1B"])
    sel_N = n_sel * 30 * NONEMB["70M"] / (100 * NONEMB["1B"])
    sel_F = n_sel * 30 * flops_per_tok["70M"] / (100 * flops_per_tok["1B"])
    h_small = n_mix * sum(hours.values()) + n_sel * hours["70M"]
    h_1b = hours["410M"] * (100 / 30) * flops_per_tok["1B"] / flops_per_tok["410M"]
    fixed["1B 100k 한 번에 대한 비율: 학습 매개변수 x 스텝 기준(적합 20개)"] = round(by_N, 2)
    fixed["같은 기준, 혼합 선택용 70M 40개 포함"] = round(by_N + sel_N, 2)
    fixed["층 x (6d^2+4096d) 상대 FLOPs 기준(적합 20개)"] = round(by_F, 2)
    fixed["같은 기준, 70M 40개 포함"] = round(by_F + sel_F, 2)
    fixed["부록 D.1 시간(8xA100)으로: 소형 실행 합계(시간)"] = round(h_small, 1)
    fixed["1B 100k 한 번의 추정 시간(410M 21시간에서 FLOPs 비로 환산, 8xA100)"] = round(h_1b, 1)
    fixed["시간 기준 비율"] = round(h_small / h_1b, 2)
    fixed["논문 F.3 표현: 추가 계산 1/5-1/50(=0.2-0.02) 배"] = [0.2, 0.02]
    fixed["F.3 가정: 소형 계산/목표 계산 = 1/100-1/1000(곡선당), 이 실험에서의 값"] = round(
        30 * sum(NONEMB[s] for s in ["70M", "160M", "305M", "410M"]) / (100 * NONEMB["1B"]), 3)
    fixed["이득: 기본 혼합 대비 '48% 더 긴 학습' = 1B 한 번의 0.48배"] = 0.48
    return fixed


# ---------------------------------------------------------------- S6 혼합 사실
def s6():
    out = {}
    names = ["CommonCrawl", "C4", "Github", "ArXiv", "Books", "StackExchange", "Wikipedia"]
    table_def = [0.67, 0.15, 0.045, 0.045, 0.045, 0.025, 0.02]
    table_opt = [0.125, 0.25, 0.1406, 0.25, 0.0938, 0.125, 0.0156]
    run_def = vec("0.66796875-0.168375-0.046875-0.04296875-0.04296875-0.02734375-0.0234375")
    run_opt = vec("0.125-0.25-0.140625-0.25-0.09375-0.125-0.01562")
    out["표 합"] = {"기본(표)": round(sum(table_def), 4), "최적(표)": round(sum(table_opt), 4), "기본(실행)": round(float(run_def.sum()), 6)}
    out["기본 혼합: 표 대 실행 비율"] = {n: [a, round(float(b), 5)] for n, a, b in zip(names, table_def, run_def)}
    out["기본 혼합: 표 대 실행의 TV 거리"] = round(0.5 * float(np.abs(np.array(table_def) - run_def).sum()), 4)
    out["기본 혼합: 실행 이름 비율을 합(1.0199)으로 정규화한 뒤 표와의 TV 거리"] = round(0.5 * float(np.abs(np.array(table_def) - run_def / run_def.sum()).sum()), 4)
    out["C4 상대 증가"] = round(float(run_def[1] / 0.15 - 1), 3)
    out["최적 혼합: 표 대 실행 TV"] = round(0.5 * float(np.abs(np.array(table_opt) - run_opt).sum()), 5)
    w = gweights(SEMANTIC)
    out["Pile 검증 가중치(5개 거친 도메인)"] = {k: round(v, 4) for k, v in w.items()}
    out["Pile 검증에서 ArXiv·Github 가중치"] = {"ArXiv": round(VW["ArXiv"], 4), "Github": round(VW["Github"], 4), "Pile-CC": round(VW["Pile-CC"], 4)}
    out["최적/기본 배율"] = {n: round(a / b, 2) for n, a, b in zip(names, table_opt, table_def)}
    # 후보 격자: find_opt.py의 dfs
    GRID_SZ = 1 / 16
    max_size = [1, 1, 0.5857, 0.2588, 0.2254, 0.1779, 0.1727]
    def dfs(depth, rs):
        res = []
        if depth == len(max_size) - 1:
            r = 1 - sum(rs)
            if 0 <= r <= max_size[depth]:
                res.append(rs + [r])
        else:
            for s in range(0, 1 + int(max_size[depth] / GRID_SZ)):
                r = GRID_SZ * int(max_size[depth] / GRID_SZ) * (2 ** (-s))
                if r < GRID_SZ:
                    r = 0.0
                res += dfs(depth + 1, rs + [r])
        return res
    cand = dfs(0, [])
    uniq = {tuple(c) for c in cand}
    out["find_opt.py 후보 혼합 수(중복 제거)"] = len(uniq)
    out["ArXiv 상한(max_size)과 최적값"] = {"max_size": 0.2588, "최적": 0.25, "최적/상한": round(0.25 / 0.2588, 3)}
    out["1 에폭 제약(최적 혼합 x 100B 토큰 = 도메인 소비량, B)"] = {n: round(a * 100, 2) for n, a in zip(names, table_opt)}
    f9 = json.loads((HERE / "fig9_reads.json").read_text())["loss_read"]
    out["그림 9에서 읽은 손실"] = f9
    out["그림 9 기본-Ours"] = round(f9["Default"] - f9["Ours"], 4)
    out["표·예측 파일(그림 8·22)의 기본/최적 1B 관측 손실"] = {"기본": 2.7133, "최적": 2.6787, "차": round(2.7133 - 2.6787, 4)}
    out["그림 9 대 관측 손실의 상수 차(기본, 최적)"] = [round(f9["Default"] - 2.7133, 4), round(f9["Ours"] - 2.6787, 4)]
    out["그림 9 다른 방법의 기본 대비 차"] = {k: round(v - f9["Default"], 4) for k, v in f9.items() if k != "Default"}
    return out


# ---------------------------------------------------------------- S7 지속 사전학습(그림 10)
def s7():
    out = {}
    orig, runs = {}, collections.OrderedDict()
    for line in open(D / "ct" / "70M.txt"):
        p, dm, loss = line.split()
        sub = "python" if "python" in dm else dm.split("/")[-1].split(".")[-2]
        parts = p.strip("/").split("/")
        if "pythia_70m_step20000" in p:
            orig[sub] = float(loss)
        else:
            runs.setdefault(ratio_of(parts[-2]), {}).setdefault(int(parts[-1]), {})[sub] = float(loss)
    pile = lambda v: sum(VW[k] * v[k] for k in VW)
    src0 = pile(orig)
    xs, ys, ys_py = [], [], []
    crit = "0.28515625-0.71484375"
    for r, v in runs.items():
        if r == crit:
            continue
        xs.append(float(r.split("-")[0])); ys.append(pile(v[10000])); ys_py.append(v[10000]["python"])
    xs, ys = np.array(xs), np.array(ys)
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    t, c, k = vp_exp(xs, ys, np.linspace(-12, 12, 481))
    # 원 손실과 같아지는 Pile 비율(식 6 적합, 4점·3계수), 대안: 2차식, 직선
    def solve(f, lo=0.0, hi=1.0):
        g = np.linspace(lo, hi, 20001); v = f(g) - src0
        idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        return float(g[idx[0]]) if len(idx) else None
    out["적합 혼합 수"] = len(xs)
    out["원 모델(20k 체크포인트)의 Pile 손실"] = round(src0, 4)
    out["식 6 적합 계수(t,c,k)"] = [round(t, 3), round(c, 4), round(k, 4)]
    out["식 6 적합 잔차 MAE(4점, 3계수, 자유도 1)"] = round(float(np.mean(np.abs(c + k * np.exp(t * xs) - ys))), 5)
    out["예측한 임계 Pile 비율(식 6)"] = solve(lambda g: c + k * np.exp(t * g))
    out["예측한 임계 Pile 비율(2차식, 같은 점)"] = solve(lambda g: np.polyval(np.polyfit(xs, ys, 2), g))
    out["예측한 임계 Pile 비율(직선)"] = solve(lambda g: np.polyval(np.polyfit(xs, ys, 1), g))
    v = runs[crit]
    out["논문이 실제로 돌린 임계 혼합 Pile 비율"] = 0.28515625
    out["그 실행의 10k 스텝 Pile 손실, 원 손실과의 차"] = [round(pile(v[10000]), 4), round(pile(v[10000]) - src0, 4)]
    out["적합 점의 Pile 손실 범위"] = [round(float(ys.min()), 4), round(float(ys.max()), 4)]
    out["python 손실: 원 모델, 임계 실행(10k)"] = [round(orig["python"], 4), round(v[10000]["python"], 4)]
    return out


# ---------------------------------------------------------------- S8 순위의 규모 의존(부록 C, 그림 11)
def s8():
    from scipy.stats import spearmanr, kendalltau
    sizes = ["70M", "160M", "305M", "410M"]
    runs = {s: {ratio_of(r): v for r, v in load(D / "RedPajama" / f"{s}.txt").items()} for s in sizes}
    ratios = [l.strip() for l in (D / "RedPajama" / "proportions.txt").read_text().split("\n") if l.strip()]
    L = {s: np.array([glosses(runs[s][r][30000], SUBSET)[1] for r in ratios]) for s in sizes}
    def lis(seq):  # 가장 긴 증가 부분수열 길이(순위 일치 정도)
        tails = []
        import bisect
        for v in seq:
            i = bisect.bisect_left(tails, v)
            tails[i:i + 1] = [v]
        return len(tails)
    out = {"혼합 수": len(ratios), "스텝": 30000}
    for a, b in itertools.combinations(sizes, 2):
        order = np.argsort(L[a])                    # a 크기에서 좋은 순
        rb = np.argsort(np.argsort(L[b]))[order]    # 그 순서대로 본 b의 순위
        out[f"{a} 대 {b}"] = {"스피어만": round(float(spearmanr(L[a], L[b])[0]), 4), "켄들 tau": round(float(kendalltau(L[a], L[b])[0]), 4),
                              "순위 일치 최장 부분수열": lis(list(rb)), "손실 범위(a)": round(float(L[a].max() - L[a].min()), 4)}
    best = {s: ratios[int(np.argmin(L[s]))] for s in sizes}
    out["각 크기에서 가장 좋은 혼합이 410M에서 차지하는 순위(1이 최고)"] = {s: int(np.argsort(np.argsort(L["410M"]))[ratios.index(best[s])]) + 1 for s in sizes}
    out["410M에서 상위 5개와 하위 5개의 손실 차"] = round(float(np.sort(L["410M"])[-5:].mean() - np.sort(L["410M"])[:5].mean()), 4)
    out["410M 손실 범위"] = round(float(L["410M"].max() - L["410M"].min()), 4)
    return out


if __name__ == "__main__":
    OUT["S1 두 도메인(식 6)"] = s1()
    OUT["S2 표 1"] = s2()
    OUT["S3 다섯 도메인(식 8)"] = s3()
    OUT["S4 RedPajama 파이프라인"] = s4()
    OUT["S5 비용"] = s5()
    OUT["S6 혼합 사실"] = s6()
    OUT["S7 지속 사전학습"] = s7()
    OUT["S8 순위의 규모 의존"] = s8()
    (HERE / "mixing_law_checks_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
    print("done")
