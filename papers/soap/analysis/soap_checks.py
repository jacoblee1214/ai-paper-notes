"""SOAP (arXiv:2409.11321 v2)의 식·알고리즘 검산과 비용 산술. numpy 만 쓰고 학습·모델·공식 코드 실행은 없다.

V1  주장 1: 이상화된 Shampoo(거듭제곱 1/2)와 Shampoo 고유기저의 Adafactor가 같은 갱신인가 (유한 데이터셋의 정확한 기댓값, float64)
V2  SOAP의 전체 V와 Adafactor의 rank-1 V̂의 차이
V3  알고리즘 3의 성질: Q=I이면 Adam, 고정 기저에서 회전 등변성(SOAP는 성립, Adam은 불성립)
V4  공식 코드 소스를 읽고 numpy로 옮긴 판(실행 아님)과 알고리즘 3 문자 그대로의 판을 같은 입력에 넣어 비교
V5  Algorithm 4(QR 거듭제곱 반복)의 수렴
V6  파라미터 수·메모리·FLOPs 산술(7.2, 7.3절 식 포함), 측정 오버헤드와의 정합성
실행: python3 analysis/soap_checks.py   (수 초, 메모리 수십 MB)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = {}


def sym_pow(A, p):
    w, Q = np.linalg.eigh(A)
    return (Q * w ** p) @ Q.T


# ------------------------------------------------------------------ V1
def alg1(Gs, g):
    L = np.mean([G @ G.T for G in Gs], 0)
    Rm = np.mean([G.T @ G for G in Gs], 0)
    return sym_pow(L, -0.5) @ g @ sym_pow(Rm, -0.5) * np.sqrt(np.trace(L)), L, Rm


def alg2(Gs, g, QL=None, QR=None):
    L = np.mean([G @ G.T for G in Gs], 0)
    Rm = np.mean([G.T @ G for G in Gs], 0)
    if QL is None:
        QL = np.linalg.eigh(L)[1]
    if QR is None:
        QR = np.linalg.eigh(Rm)[1]
    Gp = np.array([QL.T @ G @ QR for G in Gs])
    V = np.mean(Gp ** 2, 0)
    A = V.sum(1)
    C = V.sum(0)
    Vhat = np.outer(A, C) / A.sum()
    gp = QL.T @ g @ QR
    return QL @ (gp / np.sqrt(Vhat)) @ QR.T, A, C, V, Vhat, L, Rm, QL, QR


rng = np.random.default_rng(0)
v1 = {}
for (m, n, S) in [(5, 4, 6), (3, 7, 8), (6, 6, 5)]:
    Gs = rng.standard_normal((S, m, n)) * rng.uniform(0.5, 2, (1, m, 1)) * rng.uniform(0.5, 2, (1, 1, n))
    g = rng.standard_normal((m, n))
    u1, _, _ = alg1(Gs, g)
    u2, A, C, V, Vhat, L, Rm, QL, QR = alg2(Gs, g)
    lam = np.sort(np.linalg.eigvalsh(L))
    v1[f"{m}x{n}, S={S}"] = {
        "max|Alg1-Alg2|": float(np.max(np.abs(u1 - u2))), "max|u|": float(np.max(np.abs(u1))),
        "max|A - eig(L)| (증명의 A_i=lambda_i)": float(np.max(np.abs(np.sort(A) - lam))),
        "max|C - eig(R)|": float(np.max(np.abs(np.sort(C) - np.sort(np.linalg.eigvalsh(Rm))))),
        "Tr(L)-Tr(R)": float(np.trace(L) - np.trace(Rm)),
    }
# 고윳값이 겹치는 경우: G_b = 직교행렬 -> L = R = I, 임의의 직교 기저를 "고유벡터"로 써도 같은가
m = n = 4
Gs = np.array([np.linalg.qr(rng.standard_normal((m, m)))[0] for _ in range(5)])
g = rng.standard_normal((m, n))
QLr = np.linalg.qr(rng.standard_normal((m, m)))[0]
QRr = np.linalg.qr(rng.standard_normal((n, n)))[0]
u1, _, _ = alg1(Gs, g)
u2 = alg2(Gs, g, QLr, QRr)[0]
v1["겹친 고윳값 (L=R=I, 임의 직교 기저)"] = {"max|Alg1-Alg2|": float(np.max(np.abs(u1 - u2)))}
# 지수가 1/4이거나 0.4(논문 부록 A: DistributedShampoo 기본 -1/2.5)이면 같은 갱신인가
m, n, S = 6, 5, 7
Gs = rng.standard_normal((S, m, n)) * rng.uniform(0.3, 3, (1, m, 1))
g = rng.standard_normal((m, n))
u2 = alg2(Gs, g)[0]
L = np.mean([G @ G.T for G in Gs], 0)
Rm = np.mean([G.T @ G for G in Gs], 0)
pw = {}
for p in (0.25, 0.4, 0.5):
    u = sym_pow(L, -p) @ g @ sym_pow(Rm, -p)
    un, vn = u / np.linalg.norm(u), u2 / np.linalg.norm(u2)
    pw[f"인자별 지수 -{p}"] = {"단위화 갱신의 상대 차이 ||u/|u| - Adafactor/|.|||": float(np.linalg.norm(un - vn)), "코사인": float((un * vn).sum())}
v1["지수별 Shampoo vs 고유기저 Adafactor"] = pw
R["V1_claim1_equivalence"] = v1

# ------------------------------------------------------------------ V2
v2 = {}
Gs = rng.standard_normal((9, 5, 4)) * rng.uniform(0.5, 2, (1, 5, 1))
u2, A, C, V, Vhat, *_ = alg2(Gs, rng.standard_normal((5, 4)))
v2["무작위 데이터셋"] = {"||V-Vhat||_F/||V||_F": float(np.linalg.norm(V - Vhat) / np.linalg.norm(V)), "V의 특이값 비 s2/s1": float(np.linalg.svd(V, compute_uv=False)[1] / np.linalg.svd(V, compute_uv=False)[0])}
a_, c_ = rng.standard_normal(5), rng.standard_normal(4)
Gs = np.array([s * np.outer(a_, c_) for s in (1.0, -0.7, 1.3, 0.4, -1.1)])
u2, A, C, V, Vhat, *_ = alg2(Gs, np.outer(a_, c_) + 0.1 * rng.standard_normal((5, 4)))
v2["모든 기울기가 외적 a c^T의 스칼라배 (Kronecker 구조)"] = {"||V-Vhat||_F/||V||_F": float(np.linalg.norm(V - Vhat) / np.linalg.norm(V))}
R["V2_full_V_vs_adafactor"] = v2

# ------------------------------------------------------------------ V3
def adam_ref(grads, b1, b2, eps):
    m = np.zeros_like(grads[0]); v = np.zeros_like(grads[0]); out = []
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        out.append((m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps))
    return out


def soap_fixedQ(grads, QL, QR, b1, b2, eps):
    """알고리즘 3 문자 그대로(M은 원래 공간에서 누적, 매 스텝 회전), 기저 고정, 편향 보정은 Adam과 동일하게."""
    M = np.zeros_like(grads[0]); V = np.zeros_like(grads[0]); out = []
    for t, G in enumerate(grads, 1):
        Gp = QL.T @ G @ QR
        M = b1 * M + (1 - b1) * G
        Mp = QL.T @ M @ QR
        V = b2 * V + (1 - b2) * Gp * Gp
        Np = (Mp / (1 - b1 ** t)) / (np.sqrt(V / (1 - b2 ** t)) + eps)
        out.append(QL @ Np @ QR.T)
    return out


v3 = {}
m, n = 5, 4
grads = [rng.standard_normal((m, n)) for _ in range(10)]
ref = adam_ref(grads, 0.95, 0.95, 1e-8)
s = soap_fixedQ(grads, np.eye(m), np.eye(n), 0.95, 0.95, 1e-8)
v3["Q=I이면 Adam (10스텝)"] = float(max(np.max(np.abs(a - b)) for a, b in zip(ref, s)))
QL = np.linalg.qr(rng.standard_normal((m, m)))[0]
QR_ = np.linalg.qr(rng.standard_normal((n, n)))[0]
s = soap_fixedQ(grads, QL, QR_, 0.95, 0.95, 1e-8)
rot = adam_ref([QL.T @ G @ QR_ for G in grads], 0.95, 0.95, 1e-8)
v3["고정 Q: 알고리즘 3 == 회전한 기울기에 Adam을 돌린 뒤 되돌린 것 (10스텝)"] = float(max(np.max(np.abs(a - QL @ b @ QR_.T)) for a, b in zip(s, rot)))
# 회전 등변성(모멘텀 없는 한 스텝, 기저는 데이터셋 L, R의 고유기저)
Gs = rng.standard_normal((8, m, n)) * rng.uniform(0.5, 2, (1, m, 1))
g = rng.standard_normal((m, n))
P = np.linalg.qr(rng.standard_normal((m, m)))[0]
Qo = np.linalg.qr(rng.standard_normal((n, n)))[0]
uS = alg2(Gs, g)[0]
GsR = np.array([P @ G @ Qo.T for G in Gs]); gR = P @ g @ Qo.T
uSR = alg2(GsR, gR)[0]
uA = g / np.sqrt(np.mean(Gs ** 2, 0)); uAR = gR / np.sqrt(np.mean(GsR ** 2, 0))
v3["회전 등변성: SOAP |u(rot) - rot(u)|"] = float(np.max(np.abs(uSR - P @ uS @ Qo.T)))
v3["회전 등변성: Adam |u(rot) - rot(u)|"] = float(np.max(np.abs(uAR - P @ uA @ Qo.T)))
R["V3_algorithm3_properties"] = v3

# ------------------------------------------------------------------ V4
def qr_basis(Lm, Qold, Vmat, axis):
    """공식 코드 get_orthogonal_matrix_QR 를 옮긴 것: 추정 고윳값 내림차순으로 열 정렬(V도 같은 순서로 재배열), 거듭제곱 1회, QR."""
    est = np.diag(Qold.T @ Lm @ Qold)
    idx = np.argsort(-est)
    Vmat = np.take(Vmat, idx, axis=axis)
    Qs = Qold[:, idx]
    Q, _ = np.linalg.qr(Lm @ Qs)
    return Q, Vmat


def soap_code_like(grads, b1, b2, eps, f, lr=1.0):
    """공식 soap.py(커밋 a1e5535)의 step/update_preconditioner를 읽고 옮긴 판. 첫 호출은 갱신 없이 L, R만 채운다.
    exp_avg는 회전된 공간에 저장하고 기저가 바뀔 때 옛 Q로 되돌린 뒤 새 Q로 다시 투영한다. 편향 보정은 step_size에 곱한다. eps는 sqrt 뒤에 더한다."""
    m, n = grads[0].shape
    GL = np.zeros((m, m)); GR = np.zeros((n, n)); Mp = np.zeros((m, n)); V = np.zeros((m, n)); step = 0
    QL = QR_ = None; out = []
    for call, G in enumerate(grads):
        if QL is None:
            GL = (1 - b2) * G @ G.T; GR = (1 - b2) * G.T @ G
            QL = np.linalg.eigh(GL)[1][:, ::-1]; QR_ = np.linalg.eigh(GR)[1][:, ::-1]
            out.append(None)
            continue
        Gp = QL.T @ G @ QR_
        step += 1
        Mp = b1 * Mp + (1 - b1) * Gp
        V = b2 * V + (1 - b2) * Gp * Gp
        denom = np.sqrt(V) + eps
        ss = lr * np.sqrt(1 - b2 ** step) / (1 - b1 ** step)
        out.append(ss * (QL @ (Mp / denom) @ QR_.T))
        # update_preconditioner
        Mo = QL @ Mp @ QR_.T
        GL = b2 * GL + (1 - b2) * G @ G.T; GR = b2 * GR + (1 - b2) * G.T @ G
        if step % f == 0:
            QL, V = qr_basis(GL, QL, V, 0)
            QR_, V = qr_basis(GR, QR_, V, 1)
        Mp = QL.T @ Mo @ QR_
    return out


def soap_literal(grads, b1, b2, eps, f, bias="adam"):
    """알고리즘 3 문자 그대로. M은 원래 공간. 기저 갱신 규칙(정렬, QR)과 첫 호출 건너뛰기는 코드와 같게 맞춘다. 편향 보정은 표준 Adam 식(bias='adam')."""
    m, n = grads[0].shape
    L = np.zeros((m, m)); Rm = np.zeros((n, n)); M = np.zeros((m, n)); V = np.zeros((m, n)); step = 0
    QL = QR_ = None; out = []
    for G in grads:
        if QL is None:
            L = (1 - b2) * G @ G.T; Rm = (1 - b2) * G.T @ G
            QL = np.linalg.eigh(L)[1][:, ::-1]; QR_ = np.linalg.eigh(Rm)[1][:, ::-1]
            out.append(None); continue
        step += 1
        Gp = QL.T @ G @ QR_
        M = b1 * M + (1 - b1) * G
        Mp = QL.T @ M @ QR_
        V = b2 * V + (1 - b2) * Gp * Gp
        if bias == "adam":
            Np = (Mp / (1 - b1 ** step)) / (np.sqrt(V / (1 - b2 ** step)) + eps)
        else:
            Np = (np.sqrt(1 - b2 ** step) / (1 - b1 ** step)) * Mp / (np.sqrt(V) + eps)
        out.append(QL @ Np @ QR_.T)
        L = b2 * L + (1 - b2) * G @ G.T; Rm = b2 * Rm + (1 - b2) * G.T @ G
        if step % f == 0:
            QL, V = qr_basis(L, QL, V, 0)
            QR_, V = qr_basis(Rm, QR_, V, 1)
    return out


v4 = {}
m, n = 6, 5
for scale, tag in ((1.0, "|g|~1"), (1e-6, "|g|~1e-6"), (1e-8, "|g|~1e-8")):
    grads = [scale * rng.standard_normal((m, n)) for _ in range(10)]
    c = soap_code_like(grads, 0.95, 0.95, 1e-8, f=3)
    l_code = soap_literal(grads, 0.95, 0.95, 1e-8, f=3, bias="code")
    l_adam = soap_literal(grads, 0.95, 0.95, 1e-8, f=3, bias="adam")
    d1 = max(np.max(np.abs(a - b)) for a, b in zip(c[1:], l_code[1:]))
    rel = max(np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(c[1:], l_adam[1:]))
    v4[tag] = {"코드 판 대 문자 판(편향 보정을 코드와 같게), 최대 절대 차이": float(d1),
               "코드 판 대 문자 판(표준 Adam 편향 보정), 갱신의 최대 상대 차이": float(rel),
               "첫 호출의 갱신": None if c[0] is None else "있음", "1번째 호출 갱신 건너뜀(None)": c[0] is None}
R["V4_code_vs_paper_numpy_port"] = v4

# ------------------------------------------------------------------ V5
v5 = {}
m = 48
qo = np.linalg.qr(rng.standard_normal((m, m)))[0]
for name, lam in (("지수 감쇠 0.5^i", 0.5 ** np.arange(m)), ("멱법칙 i^-1.5", (np.arange(m) + 1.0) ** -1.5), ("멱법칙 i^-0.5(완만)", (np.arange(m) + 1.0) ** -0.5)):
    Lm = (qo * lam) @ qo.T
    Q = np.linalg.qr(rng.standard_normal((m, m)))[0]
    res = {}
    for k in range(1, 101):
        Q, _ = np.linalg.qr(Lm @ Q)
        if k in (1, 10, 100):
            B = Q.T @ Lm @ Q
            off = B - np.diag(np.diag(B))
            res[f"k={k}"] = float(np.linalg.norm(off) / np.linalg.norm(B))
    v5[name + " (무작위 직교 시작, 한 번 = 알고리즘 4)"] = res
R["V5_algorithm4_convergence(off-diagonal fraction of Q^T L Q)"] = v5

# ------------------------------------------------------------------ V6
def layers(d, L, ff=4, fused=True):
    """OLMo 계열 블록(GeLU, 편향 없음) 가중치 모양 (출력, 입력). 큰 쪽이 m."""
    blk = ([(3 * d, d)] if fused else [(d, d)] * 3) + [(d, d), (ff * d, d), (d, ff * d)]
    return blk * L


def counts(d, L, V=32100):
    nonemb = sum(a * b for a, b in layers(d, L))
    return {"비임베딩(행렬 가중치)": nonemb, "임베딩 하나": V * d, "총(입력 임베딩만, 묶음)": nonemb + V * d, "총(입력·출력 임베딩 분리)": nonemb + 2 * V * d}


MAXP = 10000


def optstate(shape, kind):
    """float 개수. 기울기 mn 포함(논문 7.2절 방식: AdamW 3mn)."""
    a, b = shape
    mn = a * b
    if kind == "adamw":
        return 3 * mn
    sides = [x for x in (a, b) if x <= MAXP]  # 코드: 차원이 max_precond_dim 이하인 변만 회전
    if kind == "soap":
        return 3 * mn + sum(2 * x * x for x in sides)
    mn_small = min(sides) if sides else 0
    if kind == "soap_one_sided":
        return 3 * mn + (2 * min(a, b) ** 2 if sides else 0)
    if kind == "soap_fact":
        return 2 * mn + sum(2 * x * x for x in sides)
    if kind == "soap_fact_one_sided":
        return 2 * mn + (2 * min(a, b) ** 2 if sides else 0)


def per_step_flops(shape, f, one_sided=False):
    a, b = shape
    if one_sided:
        s = min(a, b); o = max(a, b)
        mm = 2 * (s * s * o) * 3        # L(또는 R) 갱신, 투영, 역투영: 각 2*s^2*o
        qr = (2 + 8 / 3) * s ** 3 / f   # 거듭제곱 곱 2 s^3 + QR(분해와 Q 형성) 약 8/3 s^3
        return mm + qr
    mm = 6 * (a * a * b + a * b * b)
    qr = (2 + 8 / 3) * (a ** 3 + b ** 3) / f
    return mm + qr


v6 = {}
for name, (d, L, steps, B) in {"360m(폭 1024, 깊이 24)": (1024, 24, 3200, 2048 * 1024), "660m(폭 1408, 깊이 24)": (1408, 24, 6400, 2048 * 1024)}.items():
    c = counts(d, L)
    row = {"파라미터": c, "토큰 수(단계*배치)": steps * B, "토큰/총 파라미터(분리 임베딩)": round(steps * B / c["총(입력·출력 임베딩 분리)"], 2),
           "토큰/총 파라미터(묶음)": round(steps * B / c["총(입력 임베딩만, 묶음)"], 2), "토큰/비임베딩": round(steps * B / c["비임베딩(행렬 가중치)"], 2)}
    for fused in (True, False):
        shapes = layers(d, L, fused=fused)
        emb = [(32100, d)] * 2  # 임베딩과 출력층(분리 가정)
        mem = {}
        for kind in ("adamw", "soap", "soap_one_sided", "soap_fact", "soap_fact_one_sided"):
            tot = sum(optstate(s, kind) for s in shapes + emb)
            blk = sum(optstate(s, kind) for s in layers(d, 1, fused=fused))
            mem[kind] = {"블록 하나(백만 float)": round(blk / 1e6, 2), "전체(GB, fp32)": round(tot * 4 / 1e9, 2)}
        mem["soap/adamw 전체 비"] = round(sum(optstate(s, "soap") for s in shapes + emb) / sum(optstate(s, "adamw") for s in shapes + emb), 2)
        mem["soap_fact_one_sided/adamw 전체 비"] = round(sum(optstate(s, "soap_fact_one_sided") for s in shapes + emb) / sum(optstate(s, "adamw") for s in shapes + emb), 3)
        row["메모리 " + ("(fused qkv)" if fused else "(q,k,v 분리)")] = mem
    # FLOPs
    shapes = layers(d, L, fused=True) + [(32100, d)] * 2
    nmat = sum(a * b for a, b in layers(d, L)) + 32100 * d  # 행렬곱에 들어가는 파라미터(출력층 포함)
    seq = 1024
    attn = 12 * L * d * seq  # 토큰당 어텐션 점수 FLOPs(순전파 4*L*d*seq*... 의 훈련 근사: 12 L d s)
    for Bt, f, tag in ((B, 10, "2M 배치, f=10"), (256 * 1024, 80, "256k 배치, f=80")):
        model = (6 * nmat + attn) * Bt
        s_flops = sum(per_step_flops(s, f) for s in shapes[:-2]) + sum(per_step_flops(s, f, one_sided=True) for s in shapes[-2:])
        row[f"FLOPs {tag}"] = {"모델 단계당(TFLOP)": round(model / 1e12, 1), "SOAP 전처리 단계당(TFLOP)": round(s_flops / 1e12, 2), "비(%)": round(100 * s_flops / model, 3)}
    # 논문 식 m^3+n^3+2m^2n+2mn^2 대 정확한 행렬곱 FLOPs(MAC 단위) — 정사각이 아닌 층에서 L, R 갱신 항
    cmp = {}
    for nm, (a, b) in {"정사각 d x d": (d, d), "MLP d x 4d": (4 * d, d), "fused qkv 3d x d": (3 * d, d)}.items():
        paper = a ** 3 + b ** 3 + 2 * a * a * b + 2 * a * b * b
        exact = 3 * (a * a * b + a * b * b)
        cmp[nm] = {"논문 7.3절 식(MAC)": paper, "정확한 행렬곱(MAC)": exact, "논문/정확": round(paper / exact, 2)}
    row["7.3절 식 대 정확한 곱셈 수"] = cmp
    v6[name] = row
R["V6_params_memory_flops"] = v6
(ROOT / "analysis" / "soap_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(R, indent=1, ensure_ascii=False))
