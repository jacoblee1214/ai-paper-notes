"""KVTC (arXiv:2511.01815v2) 인쇄된 표 재계산, 표본 오차, 식 검산, 바이트·FLOPs·지연 세기.

입력은 논문 표(2, 3, 4, 5, 6, 8, 10, 12, 14, 19, 21, 22)를 아래에 옮겨 적은 값이다. 난수와 재표집, 모델 호출은 쓰지 않는다.
표본 오차는 논문이 인쇄한 표준오차(LM Evaluation Harness bootstrap)를 그대로 쓰고, 짝 가정(쌍 상관 rho)은 시나리오로만 둔다.
실행: python3 -I analysis/kvtc_recompute.py  (numpy, scipy, sympy). 결과는 analysis/kvtc_recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "kvtc_recompute_results.json"
R = {}


def r(x, n=3):
    return round(float(x), n)


# ---------------------------------------------------------------- S1. KV 바이트 (표 1, 본문 §2, §2의 1.6 GiB 예)
MODELS = {  # 층, KV 헤드, head_dim, 표 1의 1K 토큰 크기(MiB), 표 21 매개변수(B)
    "Qwen2.5-R1-1.5B": (28, 2, 128, 28, 1.5),
    "Qwen2.5-R1-7B": (28, 4, 128, 56, 7.1),
    "Llama-3.1-8B": (32, 8, 128, 128, 7.5),
    "Llama-3.3-70B": (80, 8, 128, 320, 69.5),
    "Mistral-NeMo-12B": (40, 8, 128, 160, 11.6),
}
s1 = {}
for name, (L, H, d, table1_mib, params_b) in MODELS.items():
    per_token = 4 * L * H * d  # 바이트 (16비트, K와 V)
    s1[name] = {
        "bytes_per_token": per_token,
        "MiB_per_1024_tokens": r(per_token * 1024 / 2**20, 2),
        "table1_MiB": table1_mib,
        "match_table1": abs(per_token * 1024 / 2**20 - table1_mib) < 0.01,
        "KiB_per_token_binary": r(per_token / 1024, 2),
        "kB_per_token_decimal": r(per_token / 1000, 2),
    }
# 본문: "29 KiB/token"(1.5B), "131 KiB/token"(Llama 8B), 9배 압축하면 "3.2 KiB/token"
s1["text_units_check"] = {
    "qwen15b_text_29": "decimal kB: %.2f, binary KiB: %.2f" % (4 * 28 * 2 * 128 / 1000, 4 * 28 * 2 * 128 / 1024),
    "llama8b_text_131": "decimal kB: %.2f, binary KiB: %.2f" % (4 * 32 * 8 * 128 / 1000, 4 * 32 * 8 * 128 / 1024),
    "qwen15b_at_9x_text_3.2": "decimal kB: %.2f, binary KiB: %.2f" % (4 * 28 * 2 * 128 / 1000 / 9, 4 * 28 * 2 * 128 / 1024 / 9),
    "note": "본문의 KiB는 십진 kB 값이다(131072 B = 128 KiB = 131.07 kB). 표 1은 이진(MiB)이라 표 1과 본문 단위가 섞여 있다.",
}
# §2의 예: 70B, 1,000줄 x 약 10토큰 = 10K 토큰, 8비트 KV
tok = 10_000
gib8 = 2 * 80 * 8 * 128 * tok * 1 / 2**30  # K,V x 층 x 헤드 x dim x 토큰 x 1바이트
s1["coding_example_GiB_8bit"] = r(gib8, 3)
R["S1_kv_bytes"] = s1

# ---------------------------------------------------------------- S2. 식 검산: Frobenius 항등식(식 5), rank 항등식, reverse water-filling
rng = np.random.default_rng(0)  # 고정 시드, 항등식 확인에만 쓴다
Dm = rng.standard_normal((50, 8))  # D: n x r (PCA 좌표)
Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
V = Q[:, :8]  # 직교 열 8개
Dq = Dm + 0.1 * rng.standard_normal(Dm.shape)
lhs = np.linalg.norm(Dm @ V.T - Dq @ V.T, "fro") ** 2
rhs = np.linalg.norm(Dm - Dq, "fro") ** 2
s2 = {"eq5_frobenius_invariance_with_orthonormal_columns": {"lhs": r(lhs, 10), "rhs": r(rhs, 10), "abs_diff": float(abs(lhs - rhs))}}
# 식 5는 V의 열이 직교정규일 때 성립한다(V^T V = I). V V^T = I(정방)일 때만이 아니라 절단된 V(p x r)에서도 성립해야 한다.
s2["eq5_note"] = "D는 r열이고 V는 p x r이라 (D-Dq)V^T의 Frobenius 노름 = ||D-Dq||_F (V^T V = I_r만 필요)"
# 절단 투영의 멱등성: P = V V^T 에서 P@P = P (반복 압축-복원이 투영 단계에서는 오차를 더하지 않는 근거)
P = V @ V.T
s2["projection_idempotent_max_abs"] = float(np.abs(P @ P - P).max())
# rank([A, AR]) = rank(A) (§2의 '공통 부분공간' 논증의 정확한 형태)
A = rng.standard_normal((30, 4)) @ rng.standard_normal((4, 10))  # rank 4
Rm = rng.standard_normal((10, 10))
s2["rank_A"] = int(np.linalg.matrix_rank(A))
s2["rank_[A,AR]"] = int(np.linalg.matrix_rank(np.hstack([A, A @ Rm])))
s2["rank_note"] = "정확한 선형 관계일 때만 성립. Procrustes 정렬은 근사라 코사인 유사도가 1이 아니다(그림 3: 키는 크게 오르고 값은 '중간')"
# 균등 분포에서 Gram 유일성: K_j = K_i R (R 직교)이면 Gram이 같다
Ki = rng.standard_normal((20, 6))
Qr, _ = np.linalg.qr(rng.standard_normal((6, 6)))
Kj = Ki @ Qr
s2["gram_equal_when_orthogonally_related_max_abs"] = float(np.abs(Ki @ Ki.T - Kj @ Kj.T).max())
# reverse water-filling: 고해상도 근사에서 비트 b_i = 0.5*log2(sigma_i^2 / theta), theta 아래 성분은 0비트. 라그랑주 정상성을 sympy로 확인
import sympy as sp

sig = sp.symbols("s1 s2 s3", positive=True)
Dd = sp.symbols("d1 d2 d3", positive=True)
lam = sp.symbols("lam")
Rate = sum(sp.log(sg / dd, 2) / 2 for sg, dd in zip(sig, Dd))  # 성분당 비트 = 0.5 log2(sigma^2/D) 에서 sigma^2 = sg
Lag = Rate + lam * (sum(Dd) - sp.Symbol("Dtot", positive=True))
stat = [sp.simplify(sp.diff(Lag, dd)) for dd in Dd]
sol = sp.solve(stat, list(Dd), dict=True)
s2["reverse_waterfilling_stationarity"] = {"d_i_solution": [str(sol[0][dd]) for dd in Dd], "meaning": "모든 성분의 왜곡 D_i가 같다(= -1/(2 ln2 lam)). 분산이 이보다 작은 성분은 0비트(성분 버림)"}
# 변환 부호화 이득 = 산술평균/기하평균 (분산 스펙트럼이 가파를수록 이득이 큼)
def coding_gain_db(var):
    var = np.asarray(var, float)
    return 10 * math.log10(var.mean() / np.exp(np.log(var).mean()))
s2["coding_gain_examples_dB"] = {
    "flat_spectrum": r(coding_gain_db([1, 1, 1, 1]), 3),
    "power_law_i^-1_n=64": r(coding_gain_db(1 / np.arange(1, 65)), 3),
    "power_law_i^-2_n=64": r(coding_gain_db(1 / np.arange(1, 65) ** 2), 3),
    "note": "KV의 실제 고유값 스펙트럼은 논문이 표로 주지 않아(그림 6 오른쪽 비트 할당만) 이득 dB는 형식 예시",
}
R["S2_derivations"] = s2

# ---------------------------------------------------------------- S3. 표 2 / 표 19 : kvtc16x 대 vanilla, 같은 문항 짝 시나리오
# 표 19의 표준오차(LM Eval Harness). QASPER는 SE가 없다(F1). 0.0으로 인쇄된 값은 0.05로 둔다.
T2 = {
    "Llama-3.1-8B": {
        "vanilla": {"GSM8K": (56.8, 1.4), "MMLU": (60.5, 0.4), "QASPER": (40.4, None), "LITM": (99.4, 0.1), "VT": (99.8, 0.2)},
        "kvtc8": {"GSM8K": (57.0, 1.4), "MMLU": (59.8, 0.4), "QASPER": (40.1, None), "LITM": (99.3, 0.1), "VT": (99.1, 0.3)},
        "kvtc16": {"GSM8K": (56.9, 1.4), "MMLU": (60.1, 0.4), "QASPER": (40.7, None), "LITM": (99.3, 0.1), "VT": (99.1, 0.3)},
        "kvtc32": {"GSM8K": (57.8, 1.4), "MMLU": (60.6, 0.4), "QASPER": (39.4, None), "LITM": (99.1, 0.1), "VT": (98.9, 0.3)},
        "kvtc64": {"GSM8K": (57.2, 1.4), "MMLU": (60.7, 0.4), "QASPER": (37.8, None), "LITM": (90.2, 0.4), "VT": (95.9, 0.6)},
        "KIVI2": {"GSM8K": (52.8, 1.4), "MMLU": (59.6, 0.4), "QASPER": (39.1, None), "LITM": (88.8, 0.4), "VT": (98.9, 0.3)},
        "GEAR2": {"GSM8K": (52.8, 1.4), "MMLU": (59.6, 0.4), "QASPER": (40.4, None), "LITM": (96.9, 0.2), "VT": (99.8, 0.2)},
        "xKV": {"GSM8K": (56.6, 1.4), "MMLU": (59.5, 0.4), "QASPER": (35.6, None), "LITM": (99.9, 0.0), "VT": (99.8, 0.2)},
    },
    "MN-Minitron-8B": {
        "vanilla": {"GSM8K": (59.1, 1.4), "MMLU": (64.3, 0.4), "QASPER": (38.2, None), "LITM": (99.8, 0.0), "VT": (99.4, 0.3)},
        "kvtc8": {"GSM8K": (60.6, 1.3), "MMLU": (64.2, 0.4), "QASPER": (39.1, None), "LITM": (99.4, 0.1), "VT": (98.8, 0.3)},
        "kvtc16": {"GSM8K": (60.3, 1.3), "MMLU": (64.1, 0.4), "QASPER": (38.6, None), "LITM": (99.3, 0.1), "VT": (98.8, 0.3)},
        "kvtc32": {"GSM8K": (59.1, 1.4), "MMLU": (63.7, 0.4), "QASPER": (37.7, None), "LITM": (86.9, 0.4), "VT": (96.0, 0.6)},
        "kvtc64": {"GSM8K": (57.8, 1.4), "MMLU": (62.1, 0.4), "QASPER": (38.1, None), "LITM": (59.5, 0.6), "VT": (93.4, 0.8)},
    },
    "Mistral-NeMo-12B": {
        "vanilla": {"GSM8K": (61.9, 1.3), "MMLU": (64.5, 0.4), "QASPER": (38.4, None), "LITM": (99.5, 0.1), "VT": (99.8, 0.2)},
        "kvtc8": {"GSM8K": (62.5, 1.3), "MMLU": (64.6, 0.4), "QASPER": (37.6, None), "LITM": (99.9, 0.0), "VT": (99.5, 0.2)},
        "kvtc16": {"GSM8K": (62.0, 1.3), "MMLU": (64.4, 0.4), "QASPER": (37.6, None), "LITM": (99.8, 0.0), "VT": (99.5, 0.2)},
        "kvtc32": {"GSM8K": (62.2, 1.3), "MMLU": (63.8, 0.4), "QASPER": (37.5, None), "LITM": (99.6, 0.1), "VT": (98.9, 0.4)},
        "kvtc64": {"GSM8K": (61.9, 1.3), "MMLU": (61.4, 0.4), "QASPER": (38.0, None), "LITM": (95.3, 0.3), "VT": (98.0, 0.4)},
        "KIVI2": {"GSM8K": (59.7, 1.4), "MMLU": (64.3, 0.4), "QASPER": (38.2, None), "LITM": (91.9, 0.3), "VT": (98.3, 0.4)},
        "GEAR2": {"GSM8K": (59.8, 1.4), "MMLU": (64.0, 0.4), "QASPER": (38.6, None), "LITM": (96.9, 0.2), "VT": (99.4, 0.3)},
        "xKV": {"GSM8K": (61.9, 1.3), "MMLU": (63.9, 0.4), "QASPER": (33.5, None), "LITM": (97.9, 0.2), "VT": (99.4, 0.3)},
    },
}
SE_FLOOR = 0.05
z95 = 1.645  # TOST 한쪽 5%


def se_of(x):
    return max(x[1], SE_FLOOR) if x[1] is not None else None


def cell_stats(a, b, rho):
    """a(변형), b(기준) 두 셀. 반환: d, SE_d(rho), z, 동등성(TOST, 5%)에 필요한 최소 한계 delta."""
    d = a[0] - b[0]
    sa, sb = se_of(a), se_of(b)
    if sa is None or sb is None:
        return d, None, None, None
    sed = math.sqrt(max(sa**2 + sb**2 - 2 * rho * sa * sb, 1e-12))
    return d, sed, d / sed, abs(d) + z95 * sed


s3 = {"kvtc16_vs_vanilla": {}, "summary": {}}
count_abs_lt1 = 0
cells_total = 0
tost_pass = {"rho0": 0, "rho0.8": 0}
cells_with_se = 0
for model, rows in T2.items():
    s3["kvtc16_vs_vanilla"][model] = {}
    for task in ("GSM8K", "MMLU", "QASPER", "LITM", "VT"):
        a, b = rows["kvtc16"][task], rows["vanilla"][task]
        d = a[0] - b[0]
        cells_total += 1
        count_abs_lt1 += abs(d) < 1.0
        entry = {"vanilla": b[0], "kvtc16": a[0], "diff": r(d, 2), "se_vanilla": b[1], "se_kvtc16": a[1]}
        for rho in (0.0, 0.8):
            dd, sed, z, dmin = cell_stats(a, b, rho)
            if sed is not None:
                entry[f"se_diff_rho{rho}"] = r(sed, 3)
                entry[f"z_rho{rho}"] = r(z, 2)
                entry[f"min_equivalence_margin_rho{rho}"] = r(dmin, 2)
                tost_pass[f"rho{rho}" if rho else "rho0"] += dmin <= 1.0
        if b[1] is not None:
            cells_with_se += 1
        s3["kvtc16_vs_vanilla"][model][task] = entry
s3["summary"] = {
    "cells": cells_total,
    "cells_with_se": cells_with_se,
    "cells_abs_diff_lt_1": int(count_abs_lt1),
    "cells_equivalence_within_1pt_provable_rho0": int(tost_pass["rho0"]),
    "cells_equivalence_within_1pt_provable_rho0.8": int(tost_pass["rho0.8"]),
    "note": "QASPER는 SE가 없어 동등성 판정 제외. 동등성은 TOST(5%)로 |d| + 1.645 SE_d <= 1 일 때만 '1점 이내 동등'을 통계적으로 보일 수 있다.",
}
# GSM8K(n=1319): 1점 동등성이 가능하려면 쌍 상관이 얼마여야 하나 (|d|가 가장 작은 경우, d=0.1)
n_gsm = 1319
se_gsm = math.sqrt(0.568 * 0.432 / n_gsm) * 100
s3["gsm8k_se_from_n1319_pct"] = r(se_gsm, 3)
need = {}
for d in (0.1, 0.5):
    # |d| + 1.645*se*sqrt(2(1-rho)) <= 1  ->  rho >= 1 - ((1-|d|)/(1.645*se))^2/2
    rho_min = 1 - ((1 - d) / (z95 * se_gsm)) ** 2 / 2
    need[f"|d|={d}"] = r(rho_min, 3)
s3["gsm8k_min_pair_correlation_for_1pt_equivalence"] = need

# 모든 kvtc 단계에서 vanilla 대비 최대 하락(점) 표 (2)
tasks = ("GSM8K", "MMLU", "QASPER", "LITM", "VT")
drops = {}
for model, rows in T2.items():
    drops[model] = {}
    for lvl in ("kvtc8", "kvtc16", "kvtc32", "kvtc64"):
        dd = {t: r(rows[lvl][t][0] - rows["vanilla"][t][0], 2) for t in tasks}
        drops[model][lvl] = {"diffs": dd, "worst": min(dd.values()), "n_drop_gt_1": sum(v < -1.0 for v in dd.values())}
s3["drops_vs_vanilla"] = drops

# 기준선과의 직접 비교 (SE가 있는 셀): kvtc16 - KIVI, kvtc16 - GEAR
cmp_rows = {}
for model in ("Llama-3.1-8B", "Mistral-NeMo-12B"):
    rows = T2[model]
    for base in ("KIVI2", "GEAR2"):
        for task in ("GSM8K", "MMLU", "LITM", "VT"):
            d, sed, z, _ = cell_stats(rows["kvtc16"][task], rows[base][task], 0.0)
            cmp_rows[f"{model}|kvtc16-{base}|{task}"] = {"diff": r(d, 2), "z_unpaired": r(z, 2)}
s3["kvtc16_vs_quant_baselines"] = cmp_rows
R["S3_table2"] = s3

# ---------------------------------------------------------------- S4. 압축률 계산(부록 B.15)과 표 19의 '창 포함' 범위 일관성
def eff_cr(ctx, cr, w=128, s=4):
    """kvtc: 첫 s토큰은 FP8(=절반 크기), 최근 w토큰은 원본. ctx/((ctx-w-s)/cr + w + s/2)"""
    return ctx / ((ctx - w - s) / cr + w + s / 2)


s4 = {"effective_cr_cr20": {}, "effective_cr_by_nominal": {}}
for ctx in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
    s4["effective_cr_cr20"][str(ctx)] = r(eff_cr(ctx, 20.0), 2)
for cr in (9.5, 20.0, 39.0, 75.0):
    s4["effective_cr_by_nominal"][str(cr)] = {str(c): r(eff_cr(c, cr), 2) for c in (2048, 8192, 32768, 131072)}
# 창 포함 CR 상한: ctx -> inf 에서 cr, 하한: ctx 가 작을수록 1에 가까움. ctx 가 얼마여야 nominal 의 절반이 되는가 (cr=20)
cr0 = 20.0
for target in (0.5, 0.75, 0.9):
    # ctx/((ctx-132)/cr + 130) = target*cr  ->  ctx (1 - target) = target*cr*(130 - 132/cr)
    ctx_need = target * cr0 * (130 - 132 / cr0) / (1 - target)
    s4[f"ctx_for_{int(target*100)}pct_of_nominal_cr20"] = r(ctx_need, 0)
# 표 19의 (CR without window, CR with window) 범위에서 암시되는 ctx
T19 = {  # (모델, 단계): ((CR_min, CR_max), (eff_min, eff_max))
    ("Llama-3.1-8B", 8): ((9, 10), (3, 9)), ("Llama-3.1-8B", 16): ((18, 22), (4, 17)),
    ("Llama-3.1-8B", 32): ((34, 44), (5, 29)), ("Llama-3.1-8B", 64): ((60, 88), (5, 45)),
    ("MN-Minitron-8B", 8): ((10, 11), (3, 9)), ("MN-Minitron-8B", 16): ((17, 21), (3, 16)),
    ("MN-Minitron-8B", 32): ((32, 46), (3, 27)), ("MN-Minitron-8B", 64): ((53, 95), (3, 38)),
    ("Mistral-NeMo-12B", 8): ((10, 11), (3, 10)), ("Mistral-NeMo-12B", 16): ((17, 20), (3, 16)),
    ("Mistral-NeMo-12B", 32): ((31, 43), (3, 29)), ("Mistral-NeMo-12B", 64): ((51, 87), (3, 47)),
}


def implied_ctx(cr, eff, w=128, s=4):
    """ctx/eff = (ctx-w-s)/cr + w + s/2  ->  ctx (1/eff - 1/cr) = (w + s/2) - (w+s)/cr"""
    den = 1 / eff - 1 / cr
    return ((w + s / 2) - (w + s) / cr) / den if den > 0 else float("inf")


imp = {}
for (model, lvl), ((c0, c1), (e0, e1)) in T19.items():
    imp[f"{model}|kvtc{lvl}"] = {"ctx_at_min": r(implied_ctx(c0, e0), 0), "ctx_at_max": r(implied_ctx(c1, e1), 0)}
s4["table19_implied_context_tokens"] = imp
s4["table19_note"] = "정수로 인쇄된 범위의 반올림 때문에 암시 ctx는 넓게 퍼진다. 하한 쪽은 수백~천 토큰(GSM8K·QASPER 프롬프트), 상한 쪽은 약 8K 이상(LITM, RULER 8K)이면 B.15 식과 모순되지 않는다."
# DEFLATE 몫 (표 14, kvtc32x, Mistral NeMo 12B)
T14 = {"Identity": (29.6, 32.4, 32.2, 32.3), "DEFLATE": (34.7, 39.5, 39.7, 42.9), "ANS": (32.8, 37.6, 36.8, 37.0), "zStandard": (34.6, 39.4, 39.9, 46.3), "LZ4": (29.5, 32.4, 32.7, 35.5)}
base = np.array(T14["Identity"])
s4["deflate_gain_over_identity_by_task(GSM8K,QASPER,LITM,VT)"] = {k: [r(x, 3) for x in np.array(v) / base] for k, v in T14.items() if k != "Identity"}
s4["deflate_mean_gain"] = r((np.array(T14["DEFLATE"]) / base).mean(), 3)
s4["deflate_text_claim"] = "본문: 양자화 위에 평균 약 1.23배"
# 목표 CR(DP 전)과 사후 CR 의 관계: 16x 목표 -> 18-22 (x1.13-1.38). 8x -> 9-10
R["S4_compression_ratio_accounting"] = s4

# ---------------------------------------------------------------- S5. PCA 행렬 저장 (표 21, 부록 B.14)와 투영 FLOPs
T21 = {  # 이름: (특징 수 p = L*H*d, 상한 cap, 논문 인쇄 KV PCA 매개변수(M), 인쇄 비율(%), 모델 매개변수(B))
    "Qwen2.5-R1-1.5B": (28 * 2 * 128, 8000, 51, 6.8, 1.5),
    "Qwen2.5-R1-7B": (28 * 4 * 128, 8000, 115, 3.2, 7.1),
    "Llama-3.1-8B": (32 * 8 * 128, 10000, 328, 8.7, 7.5),
    "Llama-3.3-70B": (80 * 8 * 128, 10000, 819, 2.4, 69.5),
    "Mistral-NeMo-12B": (40 * 8 * 128, 10000, 410, 7.1, 11.6),
}
s5 = {}
for name, (p, cap, printed_m, printed_pct, params_b) in T21.items():
    rank = min(p, cap)
    one = p * rank  # K 또는 V 하나
    both = 2 * one
    pct_one = one / (params_b * 1e9) * 100
    pct_both = both / (params_b * 1e9) * 100
    L, H, d, _, _ = MODELS[name]
    per_token_bytes = 4 * L * H * d
    bytes_matrices = both * 2  # 16비트
    # 압축으로 토큰 하나가 아끼는 바이트(20배)로 행렬 저장을 상쇄하는 캐시 토큰 수
    saved_per_token = per_token_bytes * (1 - 1 / 20)
    # 투영 FLOPs/토큰 (K, V 각각 p x rank 행렬곱, 곱셈-덧셈 2 FLOPs) 대 순전파 FLOPs/토큰 2*N
    proj_flops = 2 * 2 * p * rank
    fwd_flops = 2 * params_b * 1e9
    s5[name] = {
        "features_p": p, "rank_cap": rank, "params_one_of_K_or_V_M": r(one / 1e6, 1), "printed_M": printed_m,
        "pct_of_model_params_K_only": r(pct_one, 2), "pct_of_model_params_K_plus_V": r(pct_both, 2), "printed_pct": printed_pct,
        "printed_pct_matches_K_plus_V": abs(pct_both - printed_pct) < 0.2,
        "matrix_storage_GB_16bit_K_plus_V": r(bytes_matrices / 1e9, 3),
        "breakeven_cached_tokens_at_20x": r(bytes_matrices / saved_per_token, 0),
        "projection_GFLOP_per_token": r(proj_flops / 1e9, 3),
        "projection_over_forward_flops_pct": r(proj_flops / fwd_flops * 100, 2),
    }
R["S5_pca_matrices"] = s5

# ---------------------------------------------------------------- S6. 표 5(지연) 합계와 FLOPs·대역폭 세기
T5 = {  # (BS, ctx): comp(project, quant, deflate, total), decomp(...), recompute TTFT, kvtc decomp TTFT
    "BS8_8K": {"comp": (153, 67, 137, 379), "decomp": (156, 37, 64, 267), "recompute": 3098, "kvtc_ttft": 380, "tokens": 8 * 8192},
    "BS2_16K": {"comp": (78, 39, 66, 194), "decomp": (75, 27, 36, 143), "recompute": 1780, "kvtc_ttft": 208, "tokens": 2 * 16384},
}
s6 = {}
H100_BF16_DENSE_TFLOPS = 989.0  # NVIDIA 공개 사양(SXM, dense bf16). 가정값
PCIe5_x16_GBs = 55.0  # 실효 대역폭 가정(이론 64 GB/s의 약 85%)
PCIe4_x16_GBs = 25.0
NeMo = MODELS["Mistral-NeMo-12B"]
nemo_per_token = 4 * NeMo[0] * NeMo[1] * NeMo[2]
for key, v in T5.items():
    c, dc = v["comp"], v["decomp"]
    toks = v["tokens"]
    kv_bytes = nemo_per_token * toks
    proj_flops_total = 2 * 2 * 40960 * 10000 * toks  # K,V, p=40960, rank cap 10000
    min_ms = proj_flops_total / (H100_BF16_DENSE_TFLOPS * 1e12) * 1e3
    s6[key] = {
        "comp_sum_of_parts": sum(c[:3]), "comp_printed_total": c[3], "comp_gap_ms": c[3] - sum(c[:3]),
        "decomp_sum_of_parts": sum(dc[:3]), "decomp_printed_total": dc[3], "decomp_gap_ms": dc[3] - sum(dc[:3]),
        "ttft_ratio_recompute_over_kvtc": r(v["recompute"] / v["kvtc_ttft"], 2),
        "recompute_over_decomp_total": r(v["recompute"] / dc[3], 2),
        "kv_cache_GiB_bf16": r(kv_bytes / 2**30, 2),
        "project_min_ms_at_peak_rank10K": r(min_ms, 1),
        "project_ms_decomp_printed": dc[0],
        "implied_utilization_if_rank10K": r(min_ms / dc[0], 3),
        "project_share_of_recompute_pct": r(dc[0] / v["recompute"] * 100, 2),
        "raw_transfer_ms_pcie5_55GBs": r(kv_bytes / (PCIe5_x16_GBs * 1e9) * 1e3, 0),
        "raw_transfer_ms_pcie4_25GBs": r(kv_bytes / (PCIe4_x16_GBs * 1e9) * 1e3, 0),
        "compressed_20x_transfer_ms_pcie5": r(kv_bytes / 20 / (PCIe5_x16_GBs * 1e9) * 1e3, 1),
        "breakeven_bandwidth_GBs_raw_transfer_equals_kvtc_decomp_total": r(kv_bytes / (dc[3] * 1e-3) / 1e9, 1),
    }
s6["project_ratio_8x8K_over_2x16K"] = r(T5["BS8_8K"]["decomp"][0] / T5["BS2_16K"]["decomp"][0], 3)
s6["token_ratio"] = (8 * 8192) / (2 * 16384)
s6["assumptions"] = "H100 bf16 dense 989 TFLOP/s(공개 사양), PCIe 실효 55/25 GB/s는 가정. 논문은 오프로드 전송과의 비교를 싣지 않는다(재계산 TTFT와만 비교)."
R["S6_latency_table5"] = s6

# ---------------------------------------------------------------- S7. 부록 B.16 (vLLM + LMCache), 표 22
T22 = {  # 클라이언트 수: (vanilla 지연 s, kvtc 지연 s, vanilla TTFT s, kvtc TTFT s)
    1: (2.5, 2.5, 0.2, 0.2), 2: (2.9, 2.9, 0.3, 0.3), 4: (8.6, 9.1, 1.2, 1.7), 6: (12.7, 13.9, 2.0, 2.7),
    8: (17.3, 18.0, 2.8, 3.5), 10: (21.4, 24.2, 3.4, 4.5), 12: (155.7, 27.9, 136.6, 5.6),
    14: (180.9, 31.3, 159.0, 6.4), 16: (208.2, 37.1, 181.6, 7.3),
}
s7 = {"ratios": {}, "capacity": {}}
for n, (vl, kl, vt, kt) in T22.items():
    s7["ratios"][str(n)] = {"latency_kvtc_over_vanilla": r(kl / vl, 2), "ttft_kvtc_over_vanilla": r(kt / vt, 2)}
# 용량 산술: Llama 3.3 70B, 64K 토큰, 층 80, KV 헤드 8, dim 128
per_tok_70b = 4 * 80 * 8 * 128  # bf16 바이트/토큰
client_bf16 = per_tok_70b * 64_000
host_total = 2 * 128 * 2**30  # 2 GPU x 128 GiB
s7["capacity"] = {
    "per_client_KV_GiB_bf16_64K": r(client_bf16 / 2**30, 2),
    "per_client_KV_GiB_fp8_64K": r(client_bf16 / 2 / 2**30, 2),
    "max_clients_by_host_memory_if_bf16_stored": r(host_total / client_bf16, 1),
    "max_clients_by_host_memory_if_fp8_stored": r(host_total / (client_bf16 / 2), 1),
    "max_clients_kvtc16x_on_bf16": r(host_total / (client_bf16 / 16), 1),
    "observed_knee": "10 -> 12 clients (지연 21.4 -> 155.7 s)",
    "reading": "bf16 KV를 호스트에 저장한다면 한계는 약 12.5명이라 관찰된 12명 급증과 맞고, FP8로 저장했다면 약 25명이어야 한다. 논문은 저장 정밀도를 적지 않았다(추정).",
}
s7["note"] = "kvtc의 이득은 12명 이상(호스트 메모리가 모자라 재계산이 일어나는 구간)에서만 나온다. 10명 이하에서는 지연 +0-13%, TTFT +0-42%(표 22)."
R["S7_lmcache_table22"] = s7

# ---------------------------------------------------------------- S8. 표 8: 보정 토큰 수 x CR. 인쇄된 상관 재계산과 CR 군집 효과
rows8 = [  # (보정 K토큰, CR 목표, key err, value err, PPL, GSM, MMLU, QASP, LITM, VT, AVG 인쇄)
    (20, 32, .184, .365, 3.864, 63.0, 63.9, 34.8, 97.3, 98.9, 71.6), (20, 64, .222, .440, 3.993, 63.9, 61.7, 31.8, 88.8, 96.9, 68.6),
    (20, 256, .293, .565, 4.696, 59.6, 51.5, 23.3, 10.4, 66.8, 42.3),
    (40, 32, .172, .341, 3.828, 64.2, 63.0, 35.3, 98.7, 99.5, 72.1), (40, 64, .212, .421, 3.958, 63.7, 61.9, 32.4, 95.7, 97.8, 70.3),
    (40, 256, .285, .555, 4.865, 58.3, 50.1, 23.7, 9.2, 70.6, 42.4),
    (80, 32, .163, .322, 3.798, 63.6, 63.9, 36.0, 98.0, 99.3, 72.2), (80, 64, .204, .405, 3.934, 63.3, 62.0, 32.2, 94.5, 97.8, 70.0),
    (80, 256, .279, .543, 4.626, 60.5, 51.7, 23.3, 13.6, 83.7, 46.6),
    (160, 32, .156, .308, 3.766, 63.2, 64.3, 36.6, 99.5, 99.4, 72.6), (160, 64, .198, .394, 3.901, 64.6, 62.2, 32.8, 96.9, 97.7, 70.8),
    (160, 256, .275, .535, 4.462, 61.4, 55.5, 24.3, 34.2, 79.5, 51.0),
]
arr = np.array(rows8, float)
avg_calc = arr[:, 5:10].mean(axis=1)
s8 = {"avg_recomputed_max_abs_diff": r(np.abs(avg_calc - arr[:, 10]).max(), 3)}
printed = {"PPL~KeyErr": 0.959, "PPL~ValErr": 0.953, "AVG~KeyErr": -0.948, "AVG~ValErr": -0.939, "AVG~PPL": -0.992}
calc = {
    "PPL~KeyErr": np.corrcoef(arr[:, 4], arr[:, 2])[0, 1], "PPL~ValErr": np.corrcoef(arr[:, 4], arr[:, 3])[0, 1],
    "AVG~KeyErr": np.corrcoef(arr[:, 10], arr[:, 2])[0, 1], "AVG~ValErr": np.corrcoef(arr[:, 10], arr[:, 3])[0, 1],
    "AVG~PPL": np.corrcoef(arr[:, 10], arr[:, 4])[0, 1],
}
s8["pearson_pooled_n12"] = {k: {"printed": printed[k], "recomputed": r(v, 3)} for k, v in calc.items()}
# 군 안 상관 (보정 토큰 수만 바뀜, n=4): CR 효과를 제거
within = {}
for cr in (32, 64, 256):
    sub = arr[arr[:, 1] == cr]
    for name, a, b in (("KeyErr~AVG", 2, 10), ("PPL~AVG", 4, 10)):
        res = stats.pearsonr(sub[:, a], sub[:, b])
        within[f"CR{cr}|{name}"] = {"r": r(res.statistic, 3), "p_exact_n4": r(res.pvalue, 3)}
s8["pearson_within_cr_n4"] = within
# CR을 군 평균으로 제거한 풀링 상관
def demean(col):
    out = arr[:, col].copy()
    for cr in (32, 64, 256):
        m = arr[:, 1] == cr
        out[m] -= out[m].mean()
    return out


s8["pearson_after_removing_cr_means_n12"] = {
    "KeyErr~AVG": r(np.corrcoef(demean(2), demean(10))[0, 1], 3), "PPL~AVG": r(np.corrcoef(demean(4), demean(10))[0, 1], 3),
}
# 분산 분해: AVG 분산 중 CR 군 간 비중
tot = ((arr[:, 10] - arr[:, 10].mean()) ** 2).sum()
between = sum(((arr[arr[:, 1] == cr, 10].mean() - arr[:, 10].mean()) ** 2) * 4 for cr in (32, 64, 256))
s8["avg_variance_share_between_cr_groups"] = r(between / tot, 4)
# 보정 토큰 수에 따른 LITM(256x): 34.2, 13.6, 9.2, 10.4 -> 비단조
s8["litm_256x_by_calib_tokens(20,40,80,160K)"] = [arr[(arr[:, 0] == k) & (arr[:, 1] == 256), 8][0] for k in (20, 40, 80, 160)]
R["S8_table8_calibration"] = s8

# ---------------------------------------------------------------- S9. 표 10, 11, 12: 보정 집합 분산 대 LM Harness SE (Mistral NeMo 12B)
SE_harness = {"GSM8K": 1.3, "MMLU": 0.4, "LITM": 0.1, "VT": 0.2}
T10 = {  # 5개 보정 집합의 평균, 표준편차
    "kvtc16": {"GSM8K": (63.5, 0.9), "MMLU": (64.7, 0.3), "QASPER": (37.2, 0.4), "LITM": (99.6, 0.3), "VT": (99.7, 0.0)},
    "kvtc32": {"GSM8K": (63.1, 0.5), "MMLU": (64.4, 0.6), "QASPER": (36.1, 0.7), "LITM": (98.1, 2.0), "VT": (99.2, 0.3)},
    "kvtc64": {"GSM8K": (63.1, 1.3), "MMLU": (63.3, 0.9), "QASPER": (32.9, 0.7), "LITM": (93.1, 3.6), "VT": (98.1, 0.4)},
}
vanilla_nemo = {"GSM8K": 61.9, "MMLU": 64.5, "QASPER": 38.4, "LITM": 99.5, "VT": 99.8}
T2_32K = {"kvtc16": {"GSM8K": 62.0, "MMLU": 64.4, "QASPER": 37.6, "LITM": 99.8, "VT": 99.5},
          "kvtc32": {"GSM8K": 62.2, "MMLU": 63.8, "QASPER": 37.5, "LITM": 99.6, "VT": 98.9},
          "kvtc64": {"GSM8K": 61.9, "MMLU": 61.4, "QASPER": 38.0, "LITM": 95.3, "VT": 98.0}}
s9 = {"calibration_std_over_harness_se": {}, "mean_minus_vanilla": {}, "qasper_calib_length_gap_1-8K_vs_1-32K": {}}
for lvl, d in T10.items():
    s9["calibration_std_over_harness_se"][lvl] = {t: (r(d[t][1] / SE_harness[t], 2) if t in SE_harness else None) for t in d}
    s9["mean_minus_vanilla"][lvl] = {
        t: {"diff": r(d[t][0] - vanilla_nemo[t], 2), "se_of_mean_over_5_calibs": r(d[t][1] / math.sqrt(5), 3),
            "t_with_se_of_mean": (r((d[t][0] - vanilla_nemo[t]) / (d[t][1] / math.sqrt(5)), 1) if d[t][1] > 0 else None)}
        for t in d
    }
    s9["qasper_calib_length_gap_1-8K_vs_1-32K"][lvl] = {"1-8K(5 calib mean)": d["QASPER"][0], "1-32K(single, Table 2)": T2_32K[lvl]["QASPER"], "gap": r(T2_32K[lvl]["QASPER"] - d["QASPER"][0], 2),
                                                         "gap_over_calib_std": r((T2_32K[lvl]["QASPER"] - d["QASPER"][0]) / d["QASPER"][1], 1)}
s9["gsm8k_16x_gain_in_questions"] = r((63.5 - 61.9) / 100 * 1319, 1)
# 표 12: 코드 보정 (Mistral NeMo, GSM8K). 5개 혼합 평균 대비
T12 = {"kvtc16": {"mix": 63.5, "Python": 59.4, "C": 55.0, "Assembly": 58.9}, "kvtc32": {"mix": 63.1, "Python": 59.0, "C": 50.2, "Assembly": 55.2},
       "kvtc64": {"mix": 63.1, "Python": 56.3, "C": 54.4, "Assembly": 60.9}}
s9["code_calibration_gsm8k_drop_vs_mix"] = {lvl: {k: r(v - d["mix"], 1) for k, v in d.items() if k != "mix"} for lvl, d in T12.items()}
R["S9_calibration_variance"] = s9

# ---------------------------------------------------------------- S10. 표 3(추론 모델)과 표 4(70B MATH-500)
s10 = {"table3": {}, "table4": {}}
T3 = {  # 모델: {방법: (AIME24 mean, std, AIME25 mean, std, LCB)}
    "R1-1.5B": {"vanilla": (26.2, 4.8, 21.7, 2.9, 16.4), "kvtc8": (25.4, 5.7, 24.2, 4.0, 16.1), "kvtc16": (27.9, 6.7, 22.5, 5.2, 13.3), "DMS8": (23.3, None, None, None, 16.1)},
    "R1-7B": {"vanilla": (50.9, 4.9, 40.8, 4.3, 36.7), "kvtc8": (52.5, 3.6, 40.8, 5.2, 36.5), "kvtc16": (50.9, 6.8, 38.3, 5.5, 31.6), "DMS8": (50.0, None, None, None, 33.4)},
}
for model, rows in T3.items():
    v = rows["vanilla"]
    s10["table3"][model] = {}
    for lvl in ("kvtc8", "kvtc16"):
        k = rows[lvl]
        e = {}
        for name, (mi, si) in (("AIME24", (0, 1)), ("AIME25", (2, 3))):
            d = k[mi] - v[mi]
            se_d = math.sqrt((k[si] ** 2 + v[si] ** 2) / 8)  # 8회 평균의 SE (같은 문항, 실행 간 잡음만)
            e[name] = {"diff": r(d, 2), "se_diff_8runs": r(se_d, 2), "z": r(d / se_d, 2)}
        d_lcb = k[4] - v[4]
        e["LCB"] = {"diff": r(d_lcb, 2), "relative_pct": r(d_lcb / v[4] * 100, 1)}
        # LCB 문항 수는 논문에 없다. n별 비짝 SE와 z
        e["LCB_z_by_n"] = {str(n): r(d_lcb / (100 * math.sqrt(v[4] / 100 * (1 - v[4] / 100) / n + k[4] / 100 * (1 - k[4] / 100) / n)), 2) for n in (200, 300, 500)}
        s10["table3"][model][lvl] = e
    dms = rows["DMS8"]
    s10["table3"][model]["kvtc8_minus_DMS8_LCB"] = r(rows["kvtc8"][4] - dms[4], 2)
s10["table3_cr_note"] = "추론 모델에서 kvtc16x의 실제 CR은 18-21(창 제외). 초록의 '20x에서 추론 정확도 유지'는 AIME(노이즈 안)에는 맞고 LCB(-3.1, -5.1점)에는 맞지 않는다."
T4 = {"vanilla": (75.6, 1.92, 1), "kvtc8": (73.2, 1.98, 8), "kvtc10": (74.4, 1.95, 10), "kvtc16": (73.2, 1.98, 16), "kvtc20": (72.6, 1.99, 20)}
n_math = 500
for k, (acc, se, cr) in T4.items():
    s10["table4"][k] = {"acc": acc, "printed_se": se, "binomial_se_n500": r(math.sqrt(acc / 100 * (1 - acc / 100) / n_math) * 100, 3), "drop": r(acc - 75.6, 2)}
sedp = {}
for rho in (0.0, 0.5, 0.7, 0.8, 0.9):
    se_d = 1.95 * math.sqrt(2 * (1 - rho))
    sedp[str(rho)] = {"se_diff": r(se_d, 2), "z_for_3pt_drop": r(3.0 / se_d, 2), "z_for_1.2pt_drop": r(1.2 / se_d, 2)}
s10["table4_paired_scenarios"] = sedp
s10["table4_note"] = "논문: 20x에서 -3.0점은 '1.5 x stderr 이내'. 비짝 SE로는 그렇지만, 같은 500문항 짝 비교에서 상관 0.8이면 z=2.4. 8x(-2.4)가 10x(-1.2)보다 더 떨어져 단조롭지 않다."
R["S10_tables3_4"] = s10

# ---------------------------------------------------------------- S11. 표 6 (싱크 4토큰 압축 여부), 표 13(창 크기): 창 효과 크기
s11 = {
    "sink_skip_llama_64x": {"GSM8K": (57.2, 1.6), "MMLU": (60.7, 9.9), "QASPER": (37.8, 27.6), "LITM": (90.2, 0.0), "VT": (95.9, 61.8)},  # (싱크 4토큰 제외 kvtc▶4, 싱크도 압축 kvtc▶0)
    "window_llama_64x_w1_vs_w128": {"GSM8K": (41.2, 56.8), "MMLU": (53.8, 60.5), "QASPER": (36.5, 40.4), "LITM": (68.3, 99.4), "VT": (87.7, 99.8)},
}
s11["window_drop_points_w1_vs_w128"] = {k: r(v[0] - v[1], 1) for k, v in s11["window_llama_64x_w1_vs_w128"].items()}
s11["sink_compressed_minus_sink_skipped_points"] = {k: r(v[1] - v[0], 1) for k, v in s11["sink_skip_llama_64x"].items()}
R["S11_window_sink"] = s11

# ---------------------------------------------------------------- S12. 추가 점검: 본문 CR 서술과 DP 상태 수
s12 = {}
# 각 CR에서 (PCA 계수가 모두 int2일 때) 보존 가능한 성분 수 = p*16/CR/2 (유효 비트 = 16/CR 비트/원소, 그룹 인자 무시)
for p in (32768, 40960):
    s12[f"p={p}"] = {f"CR{cr}": {"bits_per_original_element": r(16 / cr, 3), "max_int2_components": int(p * 16 / cr / 2)} for cr in (8, 16, 32, 64)}
s12["note"] = "DP 의사코드의 양자화 형식은 {0비트, int2, int4, fp8}이고(B.17) 본문 §3.2의 'q_i는 0 이상 정수 비트 폭'과 다르다. 구현이 1·3비트를 허용하는지는 코드가 없어 확인 불가."
R["S12_bit_budget"] = s12


# ---------------------------------------------------------------- S13. 보충: xKV 명목 CR(부록 A.2.3), 표 8 군 평균 제거 상관의 p
s13 = {}
for name, (grp_layers, kv_dim_per_layer, kr, vr) in {"Llama-3.1-8B": (4, 1024, 512, 768), "Mistral-NeMo-12B": (5, 1024, 640, 960)}.items():
    dim = grp_layers * kv_dim_per_layer
    s13[name] = {"key_cr": r(dim / kr, 3), "value_cr": r(dim / vr, 3), "kv_combined_cr_nominal": r(2 * dim / (kr + vr), 3), "table2_printed_range": "1-5 (prefill 토큰만 압축, 프롬프트별 SVD 기저 저장 포함 여부 불명)"}
rr = s8["pearson_after_removing_cr_means_n12"]
df = 12 - 3 - 1
s13["table8_demeaned_p"] = {k: {"r": v, "df": df, "p_two_sided": r(2 * stats.t.sf(abs(v * math.sqrt(df / (1 - v * v))), df), 3)} for k, v in rr.items()}
R["S13_misc"] = s13

# ---------------------------------------------------------------- S14. 표 20 (LongBench 5 + RULER 5, 부록 B.13): kvtc16x 대 vanilla
T20 = {  # 과제: (vanilla, se, kvtc16, se) 모델별
    "Llama-3.1-8B": {"2WQA": (40.8, 3.3, 40.3, 3.3), "MFQA": (50.3, 2.6, 51.1, 2.6), "MQUE": (33.8, 3.1, 33.7, 3.1), "QMS": (26.9, 0.7, 26.4, 0.7), "SAMS": (47.3, 1.3, 47.0, 1.3),
                     "CWE": (94.7, 1.0, 92.4, 1.2), "FWE": (92.1, 1.2, 89.0, 1.4), "NIAH": (100.0, 0.0, 100.0, 0.0), "HPQA": (57.2, 2.2, 57.2, 2.2), "SQA": (55.7, 2.2, 55.2, 2.2), "AVG_printed": (59.9, None, 59.2, None)},
    "MN-Minitron-8B": {"2WQA": (45.8, 3.3, 46.2, 3.3), "MFQA": (42.6, 2.9, 42.6, 2.9), "MQUE": (27.4, 2.8, 27.1, 2.8), "QMS": (23.4, 0.6, 23.1, 0.6), "SAMS": (36.1, 1.6, 35.9, 1.6),
                       "CWE": (92.4, 1.2, 85.3, 1.6), "FWE": (86.2, 1.5, 86.3, 1.5), "NIAH": (100.0, 0.0, 100.0, 0.0), "HPQA": (62.0, 2.2, 62.2, 2.2), "SQA": (64.9, 2.1, 64.7, 2.1), "AVG_printed": (58.1, None, 57.3, None)},
    "Mistral-NeMo-12B": {"2WQA": (43.3, 3.3, 43.7, 3.3), "MFQA": (51.5, 2.7, 51.0, 2.7), "MQUE": (27.2, 2.8, 26.6, 2.8), "QMS": (25.7, 0.6, 25.2, 0.6), "SAMS": (45.6, 1.4, 45.9, 1.3),
                         "CWE": (93.2, 1.1, 90.9, 1.3), "FWE": (83.0, 1.7, 82.1, 1.7), "NIAH": (100.0, 0.0, 100.0, 0.0), "HPQA": (36.2, 2.1, 33.8, 2.1), "SQA": (22.4, 1.9, 22.9, 1.9), "AVG_printed": (52.8, None, 52.2, None)},
}
s14 = {}
for model, rows in T20.items():
    tasks_ = [t for t in rows if t != "AVG_printed"]
    avg_v = float(np.mean([rows[t][0] for t in tasks_]))
    avg_k = float(np.mean([rows[t][2] for t in tasks_]))
    per = {}
    for t in tasks_:
        v0, sv, k0, sk = rows[t]
        d = k0 - v0
        se = math.sqrt(max(sv**2 + sk**2, 1e-12))
        per[t] = {"diff": r(d, 2), "z_unpaired": (r(d / se, 2) if sv + sk > 0 else None)}
    s14[model] = {
        "avg_vanilla_recomputed": r(avg_v, 2), "avg_kvtc16_recomputed": r(avg_k, 2),
        "avg_printed": [rows["AVG_printed"][0], rows["AVG_printed"][2]],
        "avg_match": bool(abs(avg_v - rows["AVG_printed"][0]) < 0.06 and abs(avg_k - rows["AVG_printed"][2]) < 0.06),
        "avg_diff": r(avg_k - avg_v, 2), "per_task": per,
        "worst_task": min(per, key=lambda t: per[t]["diff"]),
    }
R["S14_table20_longbench_ruler"] = s14

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
for k, v in R.items():
    print("==", k)
    print(json.dumps(v, ensure_ascii=False)[:1500])
