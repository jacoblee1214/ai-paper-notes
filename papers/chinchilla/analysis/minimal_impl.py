"""Hoffmann 외(2022, Chinchilla)의 계산 최적 배분 분석 최소 구현. numpy와 scipy만 쓴다. 신경망 학습은 없다.

논문 식 번호
- 식 2 = 식 5 = 식 10   L(N, D) = E + A/N^alpha + B/D^beta
- 식 3 = 식 11          Huber_delta(log L_hat - log L)의 합을 L-BFGS로 최소화 (delta = 1e-3, 초기값 격자)
- 식 4                  N_opt = G (C/6)^a, D_opt = G^-1 (C/6)^b, G = (alpha A / (beta B))^(1/(alpha+beta)), a = beta/(alpha+beta)
- 표 2, 표 3, 표 A3     접근 1, 2, 3의 지수 a, b와 계산량별 최적 N, D
- 부록 F                FLOPs 계산, 표 A4
- 표 6, 표 A6           MMLU

입력
- data/svg_extracted_data.csv  Besiroglu 외(2024, arXiv:2404.10102)가 논문 그림 4에서 읽어 공개한 점 245개
  (열: Model Size, Training FLOP, loss). 저장소 epoch-research/analyzing-chinchilla, 라이선스 표기 없음. 게시본에는 넣지 않는다.
  받는 법은 README의 "재실행".

실행(이 폴더가 아니라 저장소 루트에서): python analysis/minimal_impl.py <part>
  part = fit | boot | sens | iso | tables | toy | mmlu | all   (각각 2분 안, 메모리 100 MB 안팎)
결과는 analysis/minimal_impl_results.json에 part별로 합쳐 쓴다.
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest, norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "svg_extracted_data.csv")
RESULTS = os.path.join(HERE, "minimal_impl_results.json")

# ---------------------------------------------------------------- 논문이 적은 값
# 식 10(본문의 반올림 값)과, arXiv 소스 main.tex 899-903행의 주석에 남은 반올림 전 값
PAPER_ROUNDED = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
PAPER_UNROUNDED = dict(E=math.exp(0.5267228), A=math.exp(6.0073404), B=math.exp(6.0179186),
                       alpha=0.33917084, beta=0.2849083)
# Besiroglu 외(2024) 표 1: 245점 중 손실 최상위 5점을 뺀 240점 적합
BESIROGLU = dict(E=1.8172, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658)

# 표 3(접근 1), 표 A3(접근 2, 3). 모델 크기 N, FLOPs, 토큰 수
TABLE_N = np.array([4e8, 1e9, 1e10, 67e9, 175e9, 280e9, 520e9, 1e12, 10e12])
TABLE3_FLOPS = np.array([1.92e19, 1.21e20, 1.23e22, 5.76e23, 3.85e24, 9.90e24, 3.43e25, 1.27e26, 1.30e28])
TABLE3_TOKENS = np.array([8.0e9, 20.2e9, 205.1e9, 1.5e12, 3.7e12, 5.9e12, 11.0e12, 21.2e12, 216.2e12])
TABLEA3_2_FLOPS = np.array([1.84e19, 1.20e20, 1.32e22, 6.88e23, 4.54e24, 1.18e25, 4.19e25, 1.59e26, 1.75e28])
TABLEA3_2_TOKENS = np.array([7.7e9, 20.0e9, 219.5e9, 1.7e12, 4.3e12, 7.1e12, 13.4e12, 26.5e12, 292.0e12])
TABLEA3_3_FLOPS = np.array([2.21e19, 1.62e20, 2.46e22, 1.71e24, 1.26e24, 3.52e25, 1.36e26, 5.65e26, 8.55e28])
TABLEA3_3_TOKENS = np.array([9.2e9, 27.1e9, 410.1e9, 4.1e12, 12.0e12, 20.1e12, 43.5e12, 94.1e12, 1425.5e12])
TABLE2 = {1: (0.50, 0.50), 2: (0.49, 0.51), 3: (0.46, 0.54)}  # (a, b)
ISOFLOP_BUDGETS = np.array([6e18, 1e19, 3e19, 6e19, 1e20, 3e20, 6e20, 1e21, 3e21])  # 3.2절

# 표 A6: (Chinchilla, Gopher) 과제별 정확도(%)
MMLU = {
    "abstract_algebra": (31.0, 25.0), "anatomy": (70.4, 56.3), "astronomy": (73.0, 65.8),
    "business_ethics": (72.0, 70.0), "clinical_knowledge": (75.1, 67.2), "college_biology": (79.9, 70.8),
    "college_chemistry": (51.0, 45.0), "college_computer_science": (51.0, 49.0), "college_mathematics": (32.0, 37.0),
    "college_medicine": (66.5, 60.1), "college_physics": (46.1, 34.3), "computer_security": (76.0, 65.0),
    "conceptual_physics": (67.2, 49.4), "econometrics": (38.6, 43.0), "electrical_engineering": (62.1, 60.0),
    "elementary_mathematics": (41.5, 33.6), "formal_logic": (33.3, 35.7), "global_facts": (39.0, 38.0),
    "high_school_biology": (80.3, 71.3), "high_school_chemistry": (58.1, 47.8),
    "high_school_computer_science": (58.0, 54.0), "high_school_european_history": (78.8, 72.1),
    "high_school_geography": (86.4, 76.8), "high_school_gov_and_politics": (91.2, 83.9),
    "high_school_macroeconomics": (70.5, 65.1), "high_school_mathematics": (31.9, 23.7),
    "high_school_microeconomics": (77.7, 66.4), "high_school_physics": (36.4, 33.8),
    "high_school_psychology": (86.6, 81.8), "high_school_statistics": (58.8, 50.0),
    "high_school_us_history": (83.3, 78.9), "high_school_world_history": (85.2, 75.1),
    "human_aging": (77.6, 66.4), "human_sexuality": (86.3, 67.2), "international_law": (90.9, 77.7),
    "jurisprudence": (79.6, 71.3), "logical_fallacies": (80.4, 72.4), "machine_learning": (41.1, 41.1),
    "management": (82.5, 77.7), "marketing": (89.7, 83.3), "medical_genetics": (69.0, 69.0),
    "miscellaneous": (84.5, 75.7), "moral_disputes": (77.5, 66.8), "moral_scenarios": (36.5, 40.2),
    "nutrition": (77.1, 69.9), "philosophy": (79.4, 68.8), "prehistory": (81.2, 67.6),
    "professional_accounting": (52.1, 44.3), "professional_law": (56.5, 44.5),
    "professional_medicine": (75.4, 64.0), "professional_psychology": (75.7, 68.1),
    "public_relations": (73.6, 71.8), "security_studies": (75.9, 64.9), "sociology": (91.0, 84.1),
    "us_foreign_policy": (92.0, 81.0), "virology": (53.6, 47.0), "world_religions": (87.7, 84.2),
}
# MMLU 시험 집합의 과제별 문항 수. 논문에 없고 저자의 기억에서 가져온 값이라 외부 값이다.
# 세 가지로 맞춰 봤다: 합 14042, 표 A6의 모든 정확도가 정수 개수/문항 수로 소수 첫째 자리까지 맞음,
# 문항 가중 평균이 표 6의 67.6과 60.0과 일치(mmlu_part).
MMLU_N = {
    "abstract_algebra": 100, "anatomy": 135, "astronomy": 152, "business_ethics": 100, "clinical_knowledge": 265,
    "college_biology": 144, "college_chemistry": 100, "college_computer_science": 100, "college_mathematics": 100,
    "college_medicine": 173, "college_physics": 102, "computer_security": 100, "conceptual_physics": 235,
    "econometrics": 114, "electrical_engineering": 145, "elementary_mathematics": 378, "formal_logic": 126,
    "global_facts": 100, "high_school_biology": 310, "high_school_chemistry": 203,
    "high_school_computer_science": 100, "high_school_european_history": 165, "high_school_geography": 198,
    "high_school_gov_and_politics": 193, "high_school_macroeconomics": 390, "high_school_mathematics": 270,
    "high_school_microeconomics": 238, "high_school_physics": 151, "high_school_psychology": 545,
    "high_school_statistics": 216, "high_school_us_history": 204, "high_school_world_history": 237,
    "human_aging": 223, "human_sexuality": 131, "international_law": 121, "jurisprudence": 108,
    "logical_fallacies": 163, "machine_learning": 112, "management": 103, "marketing": 234,
    "medical_genetics": 100, "miscellaneous": 783, "moral_disputes": 346, "moral_scenarios": 895,
    "nutrition": 306, "philosophy": 311, "prehistory": 324, "professional_accounting": 282,
    "professional_law": 1534, "professional_medicine": 272, "professional_psychology": 612,
    "public_relations": 110, "security_studies": 245, "sociology": 201, "us_foreign_policy": 100,
    "virology": 166, "world_religions": 171,
}


# ---------------------------------------------------------------- 식 2, 3, 11: 모수 적합
def huber(x, delta=1e-3):
    """Huber_delta(x) = x^2/2 (|x| <= delta), delta (|x| - delta/2) (그 밖)."""
    x = np.abs(np.asarray(x, dtype=float))
    return np.where(x <= delta, 0.5 * x * x, delta * (x - 0.5 * delta))


def huber_grad(x, delta=1e-3):
    return np.clip(np.asarray(x, dtype=float), -delta, delta)


def predict_log_loss(p, N, D):
    """식 11의 LSE(a - alpha ln N, b - beta ln D, e) = ln L_hat. p = (a, b, e, alpha, beta), A = exp(a) 등."""
    a, b, e, al, be = p
    t = np.stack([a - al * np.log(N), b - be * np.log(D), np.full(np.shape(N), float(e))])
    m = t.max(axis=0)
    w = np.exp(t - m)
    s = w.sum(axis=0)
    return m + np.log(s), w / s


def objective(p, N, D, L, delta=1e-3, reduce="sum", log_target=True):
    """식 3의 목적함수와 해석적 기울기. reduce='mean'은 Besiroglu 외(2024)가 전한, 저자가 실제로 쓴 평균 형태.
    log_target=False면 log 대신 손실 자체의 차를 Huber에 넣는다(민감도 확인용)."""
    pred, w = predict_log_loss(p, N, D)
    lnN, lnD = np.log(N), np.log(D)
    if log_target:
        r = pred - np.log(L)
        g = huber_grad(r, delta)
        dpred = g
    else:
        pl = np.exp(pred)
        r = pl - L
        g = huber_grad(r, delta)
        dpred = g * pl
    f = huber(r, delta).sum()
    grad = np.array([(dpred * w[0]).sum(), (dpred * w[1]).sum(), (dpred * w[2]).sum(),
                     -(dpred * w[0] * lnN).sum(), -(dpred * w[1] * lnD).sum()])
    if reduce == "mean":
        f, grad = f / len(N), grad / len(N)
    return f, grad


def fit_from(p0, N, D, L, delta=1e-3, reduce="sum", log_target=True, ftol=2.220446049250313e-09,
             gtol=1e-5, maxiter=15000, jac=True):
    """L-BFGS-B 한 번. 기본 ftol, gtol은 scipy 기본값(= Besiroglu 외가 쓴 기본 설정)."""
    args = (N, D, L, delta, reduce, log_target)
    if jac:
        res = minimize(objective, p0, args=args, jac=True, method="L-BFGS-B",
                       options=dict(ftol=ftol, gtol=gtol, maxiter=maxiter, maxfun=10 * maxiter))
    else:
        res = minimize(lambda p, *a: objective(p, *a)[0], p0, args=args, method="L-BFGS-B",
                       options=dict(ftol=ftol, gtol=gtol, maxiter=maxiter, maxfun=10 * maxiter))
    return res


def init_grid(coarse=False):
    """부록 D.2의 초기값 격자: alpha, beta in {0, .5, ..., 2}, e in {-1, ..., 1}, a, b in {0, 5, ..., 25}."""
    if coarse:  # 시험용으로 줄인 격자
        al = be = [0.0, 1.0, 2.0]
        e = [-1.0, 0.0, 1.0]
        a = b = [0.0, 10.0, 20.0]
    else:
        al = be = np.arange(0, 2.5, 0.5)
        e = np.arange(-1, 1.5, 0.5)
        a = b = np.arange(0, 30, 5)
    return [(x, y, z, u, v) for u in al for v in be for z in e for x in a for y in b]


def fit_grid(N, D, L, grid=None, **kw):
    """격자의 모든 시작점에서 적합해 목적함수가 가장 작은 수렴 결과(success)를 고른다. Epoch 노트북과 같은 선택 규칙."""
    grid = init_grid() if grid is None else grid
    best, n_ok, fvals = None, 0, []
    with np.errstate(all="ignore"):
        for p0 in grid:
            res = fit_from(np.array(p0, float), N, D, L, **kw)
            if res.success and np.isfinite(res.fun):
                n_ok += 1
                fvals.append(res.fun)
                if best is None or res.fun < best.fun:
                    best = res
    return best, n_ok, np.array(fvals)


def to_coeffs(p):
    a, b, e, al, be = p
    return dict(E=math.exp(e), A=math.exp(a), B=math.exp(b), alpha=float(al), beta=float(be))


def to_params(c):
    return np.array([math.log(c["A"]), math.log(c["B"]), math.log(c["E"]), c["alpha"], c["beta"]])


# ---------------------------------------------------------------- 식 4: 효율적 경계
def exponent_a(alpha, beta):
    """a = beta/(alpha+beta), b = alpha/(alpha+beta) = 1 - a."""
    return beta / (alpha + beta)


def G_const(c):
    return (c["alpha"] * c["A"] / (c["beta"] * c["B"])) ** (1.0 / (c["alpha"] + c["beta"]))


def n_opt(C, c):
    return G_const(c) * (np.asarray(C, float) / 6.0) ** exponent_a(c["alpha"], c["beta"])


def d_opt(C, c):
    return (np.asarray(C, float) / 6.0) ** (1 - exponent_a(c["alpha"], c["beta"])) / G_const(c)


def tokens_per_param(C, c):
    """D_opt / N_opt = G^-2 (C/6)^(b-a), b - a = (alpha - beta)/(alpha + beta)."""
    return d_opt(C, c) / n_opt(C, c)


def model_loss(N, D, c):
    return c["E"] + c["A"] / np.asarray(N, float) ** c["alpha"] + c["B"] / np.asarray(D, float) ** c["beta"]


def brute_force_n_opt(C, c, lo=1e5, hi=1e13, n=20001):
    """6ND = C 제약 아래 L(N, C/6N)의 최솟점을 로그 격자로 직접 찾는다(식 4 검산)."""
    Ns = np.exp(np.linspace(math.log(lo), math.log(hi), n))
    L = model_loss(Ns, C / (6 * Ns), c)
    i = int(np.argmin(L))
    return Ns[i]


# ---------------------------------------------------------------- 접근 2: IsoFLOP 포물선
def parabola_min(N, L):
    """L = c2 x^2 + c1 x + c0 (x = ln N)의 최솟점 N. 아래로 볼록하지 않으면 None."""
    x = np.log(N)
    c2, c1, c0 = np.polyfit(x, L, 2)
    if c2 <= 0:
        return None
    return math.exp(-c1 / (2 * c2))


def power_law_exponent(C, Y):
    """log Y = k log C + const의 기울기."""
    k, c0 = np.polyfit(np.log(C), np.log(Y), 1)
    return float(k), float(c0)


def assign_isoflop(C, lo=0.80, hi=1.10):
    """각 점을 공칭 IsoFLOP 예산에 배정한다. 읽은 FLOPs가 공칭값의 0.80-1.10배 안이면 그 예산. 아니면 -1."""
    idx = -np.ones(len(C), int)
    for j, b in enumerate(ISOFLOP_BUDGETS):
        idx[(C >= lo * b) & (C <= hi * b)] = j
    return idx


def isoflop_reconstruction(N, C, L, min_pts=5, rng=None, n_boot=0):
    """접근 2를 읽은 점에서 다시 만든다. 예산마다 포물선의 최솟점 N_opt를 구하고 N_opt ~ C^a, D_opt = C/(6 N_opt)를 맞춘다."""
    idx = assign_isoflop(C)
    Nopt, used, npts = [], [], []
    for j, b in enumerate(ISOFLOP_BUDGETS):
        m = idx == j
        if m.sum() < min_pts:
            continue
        nm = parabola_min(N[m], L[m])
        if nm is None or not (N[m].min() <= nm <= N[m].max()):
            continue
        Nopt.append(nm)
        used.append(b)
        npts.append(int(m.sum()))
    used, Nopt = np.array(used), np.array(Nopt)
    a, _ = power_law_exponent(used, Nopt)
    out = dict(budgets=used.tolist(), n_points=npts, N_opt=Nopt.tolist(), a=a)
    if n_boot:
        rng = np.random.default_rng(0) if rng is None else rng
        aa = []
        for _ in range(n_boot):
            Nb, Cb, Lb, ib = [], [], [], []
            for j in range(len(ISOFLOP_BUDGETS)):
                mj = np.where(idx == j)[0]
                if len(mj) < min_pts:
                    continue
                s = rng.choice(mj, size=len(mj), replace=True)
                Nb += list(N[s]); Cb += list(C[s]); Lb += list(L[s])
            Nb, Cb, Lb = map(np.array, (Nb, Cb, Lb))
            r = isoflop_reconstruction(Nb, Cb, Lb, min_pts=min_pts)
            if len(r["budgets"]) >= 4:
                aa.append(r["a"])
        out["a_boot_10_50_90"] = np.percentile(aa, [10, 50, 90]).tolist()
        out["a_boot_n_valid"] = len(aa)
    return out


# ---------------------------------------------------------------- 부록 F: FLOPs, 파라미터 수
def forward_flops_per_seq(n_layer, d_model, ffw, n_heads, kv, seq, vocab):
    """부록 F의 순전파 FLOPs(시퀀스당): 임베딩 + 층 x (어텐션 + 밀집 블록) + 최종 로짓."""
    kh = kv * n_heads
    emb = 2 * seq * vocab * d_model
    attn = (2 * 3 * seq * d_model * kh + 2 * seq * seq * kh + 3 * n_heads * seq * seq
            + 2 * seq * seq * kh + 2 * seq * kh * d_model)
    dense = 2 * seq * (d_model * ffw + d_model * ffw)
    return emb + n_layer * (attn + dense) + 2 * seq * d_model * vocab


def train_flops_appendix_f(n_layer, d_model, ffw, n_heads, kv, seq, vocab, tokens):
    """역전파는 순전파의 2배(부록 F). 총 = 3 x 순전파 x 시퀀스 수."""
    return 3 * forward_flops_per_seq(n_layer, d_model, ffw, n_heads, kv, seq, vocab) * tokens / seq


def nonembed_params(n_layer, d_model, ffw, n_heads, kv):
    return n_layer * (4 * d_model * kv * n_heads + 2 * d_model * ffw)


# ---------------------------------------------------------------- 비임베딩 대 총 파라미터 장난감 (Kaplan과의 불일치 후보)
def toy_embedding_exponent(c, aspect=40.0, n_vocab=50257, n_ctx=1024, d_grid=None, window=(1e5, 3e8)):
    """총 파라미터 N_T와 총 계산 C_T = 6 N_T D에서 Chinchilla형 최적이 정확히 주어진 법칙(c)을 따른다고 가정한다.
    같은 모델을 Kaplan 방식(비임베딩 N_E = 12 n d^2, n = d/aspect, 계산 C_E = 6 N_E D)으로 다시 읽으면
    N_E ~ C^a의 지수가 얼마가 되는지를 본다. 논문 학습이 아니라 정의의 효과만 보는 산술이다(Pearce & Song 2024와 같은 발상)."""
    d = np.exp(np.linspace(math.log(16), math.log(2e5), 600)) if d_grid is None else d_grid
    n_layer = d / aspect
    NE = 12 * n_layer * d * d
    NT = NE + (n_vocab + n_ctx) * d
    # 각 모델이 자기 크기에 대한 계산 최적 토큰 수로 학습되었다고 본다: D*(N_T) = C/(6 N_T), C는 N_T가 최적이 되는 예산.
    # N_opt(C) = G (C/6)^a 의 역: C = 6 (N_T/G)^(1/a)
    a = exponent_a(c["alpha"], c["beta"])
    G = G_const(c)
    C_T = 6 * (NT / G) ** (1 / a)
    D = C_T / (6 * NT)
    C_E = 6 * NE * D
    out = {}
    for name, X, Y in (("N_T~C_T", NT, C_T), ("N_E~C_T", NE, C_T), ("N_E~C_E", NE, C_E)):
        m = (NE >= window[0]) & (NE <= window[1])
        k, _ = power_law_exponent(Y[m], X[m])
        out[name] = k
    # 국소 기울기(N_E 대 C_E)
    loc = np.gradient(np.log(NE), np.log(C_E))
    out["local_N_E_vs_C_E"] = {f"{x:.0e}": float(np.interp(math.log(x), np.log(NE), loc)) for x in (1e3, 1e5, 1e6, 1e7, 1e8, 3e8, 1e9, 1e10, 1e11)}
    out["window_N_E"] = list(window)
    out["a_true"] = a
    return out


# ---------------------------------------------------------------- 데이터
def load_points(path=DATA):
    rows = list(csv.DictReader(open(path)))
    N = np.array([float(r["Model Size"]) for r in rows])
    C = np.array([float(r["Training FLOP"]) for r in rows])
    L = np.array([float(r["loss"]) for r in rows])
    D = C / (6.0 * N)  # Epoch 노트북과 같은 정의
    return N, D, C, L


def outlier_mask(L, k=5):
    """손실 상위 k개를 뺀다(Epoch 노트북의 규칙: 손실이 k번째로 큰 값보다 작은 점만 남김)."""
    thr = np.sort(L)[-k]
    return L < thr


def save(part, obj):
    allr = {}
    if os.path.exists(RESULTS):
        allr = json.load(open(RESULTS))
    allr[part] = obj
    json.dump(allr, open(RESULTS, "w"), ensure_ascii=False, indent=1, default=float)


def coef_summary(c):
    return dict(c, a=exponent_a(c["alpha"], c["beta"]))


# ---------------------------------------------------------------- 각 part
def part_fit():
    N, D, C, L = load_points()
    m5 = outlier_mask(L)
    out = dict(n_all=int(len(N)), n_240=int(m5.sum()))
    # 반올림 전/후 논문 계수가 데이터에 얼마나 맞는지: 목적함수(합)와 log 잔차
    for name, c in (("paper_rounded", PAPER_ROUNDED), ("paper_unrounded", PAPER_UNROUNDED), ("besiroglu", BESIROGLU)):
        p = to_params(c)
        for tag, mk in (("240", m5), ("245", np.ones(len(N), bool))):
            f, _ = objective(p, N[mk], D[mk], L[mk])
            r = predict_log_loss(p, N[mk], D[mk])[0] - np.log(L[mk])
            out[f"obj_{name}_{tag}"] = float(f)
            out[f"resid_mean_{name}_{tag}"] = float(r.mean())
    t0 = time.time()
    for tag, mk in (("240", m5), ("245", np.ones(len(N), bool))):
        best, n_ok, fv = fit_grid(N[mk], D[mk], L[mk], reduce="sum")
        c = to_coeffs(best.x)
        out[f"grid_sum_{tag}"] = dict(coef_summary(c), obj=float(best.fun), n_success=n_ok, n_starts=len(init_grid()),
                                       frac_within_1em6_of_best=float(np.mean(fv < best.fun + 1e-6)),
                                       frac_within_1em3_of_best=float(np.mean(fv < best.fun + 1e-3)))
        out[f"tokens_per_param_{tag}"] = {f"{x:.0e}": float(tokens_per_param(x, c)) for x in (1e20, 1e22, 5.76e23, 1e25, 1e26)}
        out[f"time_{tag}"] = time.time() - t0
    # 저자 설정 추정: 평균 목적함수 + 기본 허용오차 + 전체 격자. 목적함수 값은 합 기준으로 다시 잰다
    best, n_ok, fv = fit_grid(N[m5], D[m5], L[m5], reduce="mean")
    c = to_coeffs(best.x)
    out["grid_mean_240"] = dict(coef_summary(c), obj_sum=float(objective(best.x, N[m5], D[m5], L[m5])[0]), n_success=n_ok)
    save("fit", out)
    return out


def part_sens():
    """최적화 설정에 따른 흔들림. 같은 240점(기본)에서 한 번에 하나씩 바꾼다. 격자는 시험용 27개에서 시작해 필요하면 전체."""
    N, D, C, L = load_points()
    m5 = outlier_mask(L)
    n, d, l = N[m5], D[m5], L[m5]
    grid = init_grid(coarse=True)
    out = {}
    base = dict(delta=1e-3, reduce="sum", log_target=True)

    def run(tag, **kw):
        best, n_ok, fv = fit_grid(n, d, l, grid=grid, **dict(base, **kw))
        out[tag] = dict(coef_summary(to_coeffs(best.x)), obj=float(best.fun), n_success=n_ok, n_starts=len(grid))

    TIGHT = dict(ftol=1e-15, gtol=1e-12, maxiter=20000)
    # 기본 허용오차(scipy 기본)로 돌린 것과 조인 허용오차로 끝까지 수렴시킨 것을 모두 낸다
    run("base_default_tol")
    run("base_tight", **TIGHT)
    for dl in (1e-4, 1e-2, 1e-1, 1.0):
        run(f"delta_{dl:g}_default_tol", delta=dl)
        run(f"delta_{dl:g}_tight", delta=dl, **TIGHT)
    run("mean_default_tol", reduce="mean")
    run("mean_tight", reduce="mean", **TIGHT)
    run("raw_loss_target_tight", log_target=False, **TIGHT)
    # 계산량이 작은 점을 뺀다 (3.4절: 낮은 C의 잔차가 크다)
    for thr in (1e19, 1e20):
        mk = C[m5] >= thr
        best, n_ok, _ = fit_grid(n[mk], d[mk], l[mk], grid=grid, **TIGHT)
        out[f"C_ge_{thr:.0e}"] = dict(coef_summary(to_coeffs(best.x)), obj=float(best.fun), n=int(mk.sum()))
    # 접근 3의 반올림 전 계수를 시작점으로 하고 평균 목적함수를 기본 허용오차로 돌릴 때(= 저자 설정 추정)
    r = fit_from(to_params(PAPER_UNROUNDED), n, d, l, reduce="mean")
    out["mean_from_paper_unrounded"] = dict(coef_summary(to_coeffs(r.x)), obj_sum=float(objective(r.x, n, d, l)[0]),
                                            nit=int(r.nit), message=str(r.message))
    r = fit_from(to_params(PAPER_UNROUNDED), n, d, l, reduce="sum")
    out["sum_from_paper_unrounded"] = dict(coef_summary(to_coeffs(r.x)), obj_sum=float(objective(r.x, n, d, l)[0]),
                                           nit=int(r.nit), message=str(r.message))
    save("sens", out)
    return out


def part_boot(n_boot=1000, seed=0):
    """부트스트랩. (가) Epoch 방식: 240점 복원추출, 최적점에서 시작. (나) 논문 방식: 80% 비복원 100회, 평균 목적함수와 기본 허용오차."""
    N, D, C, L = load_points()
    m5 = outlier_mask(L)
    n, d, l = N[m5], D[m5], L[m5]
    rng = np.random.default_rng(seed)
    best, _, _ = fit_grid(n, d, l, grid=init_grid(coarse=True))
    p_star = best.x
    out = dict(point=coef_summary(to_coeffs(p_star)))
    TIGHT = dict(ftol=1e-15, gtol=1e-12, maxiter=20000)

    def boot_a(tol):
        rr = np.random.default_rng(seed)
        P_ = []
        for _ in range(n_boot):
            s = rr.integers(0, len(n), len(n))
            P_.append(fit_from(p_star, n[s], d[s], l[s], reduce="sum", **tol).x)
        P_ = np.array(P_)
        return P_, P_[:, 4] / (P_[:, 3] + P_[:, 4])

    # (가) 끝까지 수렴시킨 부트스트랩(허용오차를 조임)과 (나) 기본 허용오차로 같은 일을 한 것(조기 종료 인공물)
    P, a_ = boot_a(TIGHT)
    _, a_default = boot_a({})
    out["epoch_style_default_tol_artifact"] = dict(a_sd=float(a_default.std(ddof=1)), a_10_90=np.percentile(a_default, [10, 90]).tolist(),
                                                   width_80=float(np.diff(np.percentile(a_default, [10, 90]))[0]))
    out["epoch_style"] = dict(n_boot=n_boot, a_mean=float(a_.mean()), a_sd=float(a_.std(ddof=1)),
                              a_10_90=np.percentile(a_, [10, 90]).tolist(),
                              alpha_sd=float(P[:, 3].std(ddof=1)), beta_sd=float(P[:, 4].std(ddof=1)),
                              alpha_10_90=np.percentile(P[:, 3], [10, 90]).tolist(),
                              beta_10_90=np.percentile(P[:, 4], [10, 90]).tolist(),
                              corr_alpha_logA=float(np.corrcoef(P[:, 3], P[:, 0])[0, 1]),
                              corr_beta_logB=float(np.corrcoef(P[:, 4], P[:, 1])[0, 1]),
                              corr_alpha_beta=float(np.corrcoef(P[:, 3], P[:, 4])[0, 1]),
                              A_log_sd=float(P[:, 0].std(ddof=1)), B_log_sd=float(P[:, 1].std(ddof=1)), E_sd=float(np.exp(P[:, 2]).std(ddof=1)))
    # 필요한 표본 수: a의 80% 구간 폭 0.001을 얻으려면 (폭 ~ 1/sqrt(n))
    w = np.diff(np.percentile(a_, [10, 90]))[0]
    out["epoch_style"]["width_80"] = float(w)
    out["epoch_style"]["n_factor_for_width_0.001"] = float((w / 0.001) ** 2)
    out["epoch_style"]["n_needed_for_width_0.001"] = float(len(n) * (w / 0.001) ** 2)
    # 논문 방식: 80% 표본 100회, 평균 목적함수, scipy 기본 허용오차, 시작점은 반올림 전 논문 계수(저자 최적점으로 가정)
    for tag, start in (("from_paper_unrounded", to_params(PAPER_UNROUNDED)), ("from_our_optimum", p_star)):
        A_ = []
        moved = []
        for _ in range(100):
            s = rng.choice(len(n), size=int(0.8 * len(n)), replace=False)
            r = fit_from(start, n[s], d[s], l[s], reduce="mean")
            A_.append(r.x)
            moved.append(float(np.abs(r.x - start).max()))
        A_ = np.array(A_)
        aa = A_[:, 4] / (A_[:, 3] + A_[:, 4])
        out[f"paper_style_mean_{tag}"] = dict(a_10_90=np.percentile(aa, [10, 90]).tolist(), a_median=float(np.median(aa)),
                                              start_a=float(start[4] / (start[3] + start[4])),
                                              max_param_move_median=float(np.median(moved)))
    # 같은 80% 표본이어도 합 목적함수로 끝까지 수렴시키면?
    A_ = []
    for _ in range(100):
        s = rng.choice(len(n), size=int(0.8 * len(n)), replace=False)
        r = fit_from(to_params(PAPER_UNROUNDED), n[s], d[s], l[s], reduce="sum", ftol=1e-14, gtol=1e-12)
        A_.append(r.x)
    A_ = np.array(A_)
    aa = A_[:, 4] / (A_[:, 3] + A_[:, 4])
    out["paper_style_sum_converged"] = dict(a_10_90=np.percentile(aa, [10, 90]).tolist(), a_median=float(np.median(aa)))
    save("boot", out)
    return out


def part_iso():
    N, D, C, L = load_points()
    out = {}
    for tag, mk in (("245", np.ones(len(N), bool)), ("240", outlier_mask(L))):
        out[tag] = isoflop_reconstruction(N[mk], C[mk], L[mk], n_boot=300)
    save("iso", out)
    return out


def part_tables():
    out = {}
    for name, F, T in (("approach1_table3", TABLE3_FLOPS, TABLE3_TOKENS), ("approach2_tableA3", TABLEA3_2_FLOPS, TABLEA3_2_TOKENS),
                       ("approach3_tableA3", TABLEA3_3_FLOPS, TABLEA3_3_TOKENS)):
        ratio6 = F / (6 * TABLE_N * T)
        a, _ = power_law_exponent(F, TABLE_N)
        b, _ = power_law_exponent(F, T)
        # 로컬 기울기(곡률 확인): 작은 4행과 큰 4행
        a_lo, _ = power_law_exponent(F[:4], TABLE_N[:4])
        a_hi, _ = power_law_exponent(F[-4:], TABLE_N[-4:])
        out[name] = dict(a_fit=a, b_fit=b, a_first4=a_lo, a_last4=a_hi, flops_over_6ND=ratio6.tolist(),
                         tokens_per_param=(T / TABLE_N).tolist())
    # 접근 3 닫힌 식과 표 A3의 대조: 반올림 값 대 반올림 전 값
    for name, c in (("rounded", PAPER_ROUNDED), ("unrounded", PAPER_UNROUNDED), ("besiroglu", BESIROGLU)):
        F = 6 * TABLE_N * TABLEA3_3_TOKENS  # 표의 토큰 수가 맞다고 보고 6ND로 계산량을 복원(175B 행의 FLOPs 오탈자 회피)
        pred_N = n_opt(F, c)
        out[f"closed_form_{name}"] = dict(N_opt_over_table=(pred_N / TABLE_N).tolist(), a=exponent_a(c["alpha"], c["beta"]),
                                          G=G_const(c))
    out["table2_a_from_alpha_beta"] = {k: exponent_a(c["alpha"], c["beta"]) for k, c in
                                       (("rounded", PAPER_ROUNDED), ("unrounded", PAPER_UNROUNDED), ("besiroglu", BESIROGLU))}
    # 표 3에서 20 토큰/파라미터가 어디서 나오는가
    out["approach1_tokens_per_param"] = (TABLE3_TOKENS / TABLE_N).tolist()
    # Chinchilla와 Gopher의 학습 계산량
    ch = dict(n_layer=80, d_model=8192, ffw=32768, n_heads=64, kv=128)
    go = dict(n_layer=80, d_model=16384, ffw=65536, n_heads=128, kv=128)
    comp = {}
    for nm, cfg, Nn, Dd in (("Gopher", go, 280e9, 300e9), ("Chinchilla", ch, 70e9, 1.4e12)):
        comp[nm] = dict(sixND_nominal=6 * Nn * Dd,
                        appendixF=train_flops_appendix_f(**cfg, seq=2048, vocab=32000, tokens=Dd),
                        nonembed_params=nonembed_params(**cfg),
                        sixND_nonembed=6 * nonembed_params(**cfg) * Dd)
    comp["ratio_chin_over_gopher_6ND_nominal"] = comp["Chinchilla"]["sixND_nominal"] / comp["Gopher"]["sixND_nominal"]
    comp["ratio_chin_over_gopher_appendixF"] = comp["Chinchilla"]["appendixF"] / comp["Gopher"]["appendixF"]
    out["gopher_vs_chinchilla_compute"] = comp
    # 표 A4 재현 시도: 부록 F 식, N은 표의 값. 시퀀스 길이는 논문에 없어 512-2048을 모두 본다
    rows = [(73e6, 10, 640, 2560, 10, 64, 1.03), (305e6, 20, 1024, 4096, 16, 64, 1.10), (552e6, 24, 1280, 5120, 10, 128, 1.08),
            (1.1e9, 26, 1792, 7168, 14, 128, 1.04), (1.6e9, 28, 2048, 8192, 16, 128, 1.03), (6.8e9, 40, 3584, 14336, 28, 128, 0.99)]
    a4 = {"paper": [r[-1] for r in rows]}
    for s in (512, 1024, 2048):
        a4[f"seq{s}"] = [train_flops_appendix_f(nl, d, f, h, k, s, 32000, 1.0) / (6 * Np) for (Np, nl, d, f, h, k, _) in rows]
    out["tableA4_ratio_reimpl"] = a4
    save("tables", out)
    return out


def part_toy():
    out = {}
    for nm, c in (("paper_unrounded", PAPER_UNROUNDED), ("besiroglu", BESIROGLU)):
        out[nm] = toy_embedding_exponent(c)
        out[nm + "_window_1e3_1e8"] = toy_embedding_exponent(c, window=(1e3, 1e8))
        out[nm + "_aspect_80"] = toy_embedding_exponent(c, aspect=80.0)
    save("toy", out)
    return out


def mmlu_diff(p1, p2, n):
    """문항 가중(micro) 평균 차와 비짝 z 검정. 같은 문항에 두 모델이 응답하지만 문항별 응답이 없어 짝 검정은 못 한다."""
    n = np.asarray(n, float)
    m1, m2 = (p1 * n).sum() / n.sum(), (p2 * n).sum() / n.sum()
    var = ((p1 * (1 - p1) * n).sum() + (p2 * (1 - p2) * n).sum()) / n.sum() ** 2
    se = math.sqrt(var)
    return m1, m2, m1 - m2, se, (m1 - m2) / se


def part_mmlu():
    names = list(MMLU)
    p1 = np.array([MMLU[k][0] for k in names]) / 100
    p2 = np.array([MMLU[k][1] for k in names]) / 100
    n = np.array([MMLU_N[k] for k in names])
    out = dict(n_total=int(n.sum()))
    # 내부 일관성
    ok = all(abs(round(p * 100 * nn / 100) / nn * 100 - p * 100) < 0.051 for ps in (p1, p2) for p, nn in zip(ps, n))
    out["accuracy_granularity_ok"] = bool(ok)
    macro1, macro2 = p1.mean(), p2.mean()
    out["macro"] = dict(chinchilla=macro1 * 100, gopher=macro2 * 100, diff=(macro1 - macro2) * 100)
    m1, m2, dm, se, z = mmlu_diff(p1, p2, n)
    out["micro"] = dict(chinchilla=m1 * 100, gopher=m2 * 100, diff=dm * 100, se_unpaired=se * 100, z=z,
                        ci95=[(dm - 1.96 * se) * 100, (dm + 1.96 * se) * 100], p_two_sided=2 * norm.sf(abs(z)))
    # 문항 수를 모를 때의 민감도: 모든 과제 100문항(최악), 모든 과제 같은 비중(246문항)
    for tag, nn in (("all_100", np.full(57, 100)), ("equal_246", np.full(57, 14042 // 57))):
        _, _, dm_, se_, z_ = mmlu_diff(p1, p2, nn)
        out[f"macro_if_{tag}"] = dict(diff=dm_ * 100, se=se_ * 100, z=z_, ci95=[(dm_ - 1.96 * se_) * 100, (dm_ + 1.96 * se_) * 100])
    # 과제 부호 검정: 51 대 4 (같음 2)
    diff = p1 - p2
    better, worse, same = int((diff > 1e-9).sum()), int((diff < -1e-9).sum()), int((np.abs(diff) <= 1e-9).sum())
    out["sign_test"] = dict(better=better, worse=worse, same=same,
                            p_two_sided=binomtest(better, better + worse, 0.5).pvalue)
    # 과제별 비짝 z와 Holm 보정
    se_t = np.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    z_t = np.where(se_t > 0, diff / np.where(se_t > 0, se_t, 1), 0.0)
    pv = 2 * norm.sf(np.abs(z_t))
    order = np.argsort(pv)
    holm = np.zeros(57, bool)
    for rank, i in enumerate(order):
        if pv[i] <= 0.05 / (57 - rank):
            holm[i] = True
        else:
            break
    out["per_task"] = {"n_p_below_0.05": int((pv < 0.05).sum()), "n_holm_significant": int(holm.sum()),
                       "holm_sig_better": int((holm & (diff > 0)).sum()), "holm_sig_worse": int((holm & (diff < 0)).sum()),
                       "worse_tasks": {names[i]: [float(diff[i] * 100), float(pv[i])] for i in range(57) if diff[i] < -1e-9}}
    save("mmlu", out)
    return out


PARTS = dict(fit=part_fit, sens=part_sens, boot=part_boot, iso=part_iso, tables=part_tables, toy=part_toy, mmlu=part_mmlu)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k in (PARTS if which == "all" else [which]):
        t0 = time.time()
        r = PARTS[k]()
        print(f"[{k}] {time.time() - t0:.1f}s")
        print(json.dumps(r, ensure_ascii=False, indent=1, default=float)[:3000])
