"""Tian 외(2025, arXiv:2507.17634, WSM) 검증 계산. numpy와 scipy만 쓴다. 신경망 학습과 표본 추출은 없다.

part
  theorem  정리 3.1(식 5)과 식 (4)의 항등식을 임의의 기울기 수열로 확인하고, 단조성·비음수 조건을 점검한다
  fig2     그림 2의 막대 값(EMA, 선형, 코사인, 1-sqrt)을 정리 3.1로 다시 계산해 읽은 값과 비교한다
  stairs   체크포인트 간격 때문에 생기는 계단 근사와 마지막 구간의 최소 학습률, 합 w_i의 오차
  quad     1차원 이차 모형(곡률 h, 잡음 σ)에서 병합과 실제 감쇠의 평균·분산을 닫힌 선형 재귀 계수로 비교한다(표본 없음)
  tables   표 1-4, 7-9의 평균·상대 증가율·집계 재계산과 초록의 수치 대조
  fig4     그림 4(병합 기간 분석)의 벡터 마커에서 곡선 값을 읽고 표 3의 최고값과 대조, 병합 기간·방식별 분해
  fig3     그림 3 첫 패널(Overall Average)에서 WSD 곡선, 병합 전 곡선, 병합 곡선의 값을 읽어 같은 토큰 위치끼리 비교
  sft      표 2·8·9(SFT)의 평균과 가중 평균 재계산, 60개 과제 짝 비교
  stats    표 7의 41개 벤치마크로 짝 비교(부호 검정, t, Wilcoxon), 병합 방식끼리 차이, GPQA·HumanEval 표본 크기 점검
  all      위를 모두

실행: 저장소 루트에서 python wsm_merging/analysis/wsm_checks.py <part>   (각각 수 초, 메모리 100 MB 안팎)
입력: 표 값은 논문 PDF의 표에서 옮겨 이 파일에 적었다. 결과: analysis/wsm_checks_results.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "wsm_checks_results.json")


def save(part, obj):
    cur = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    cur[part] = obj
    json.dump(cur, open(RESULTS, "w"), indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ 정리 3.1
def c_from_w(w):
    """식 (5). w = [w_1..w_k] (비증가, 0 이상, w_1 이하 1). 반환 c = [c_0..c_k]."""
    w = np.asarray(w, float)
    k = len(w)
    c = np.zeros(k + 1)
    c[0] = 1 - w[0]
    c[1:k] = w[:-1] - w[1:]
    c[k] = w[-1]
    return c


def w_from_c(c):
    """식 (13). w_i = sum_{j>=i} c_j, i = 1..k."""
    c = np.asarray(c, float)
    return np.cumsum(c[::-1])[::-1][1:]


def merge_direct(theta0, g, c):
    """체크포인트 θ_{n+j} = θ_n - sum_{l<=j} g_{n+l-1}를 만들어 식 (1)로 합친다."""
    k = len(c) - 1
    th = [theta0.copy()]
    for j in range(1, k + 1):
        th.append(th[-1] - g[j - 1])
    return sum(c[j] * th[j] for j in range(k + 1))


def merge_as_decay(theta0, g, w):
    """식 (4). θ_n - sum_i w_i g_{n+i-1}."""
    return theta0 - sum(w[i] * g[i] for i in range(len(w)))


# 감쇠 곡선 w(t) (그림 2의 식)
FAMILIES = {
    "ema": lambda t: 1 - 0.1 ** (1 - t),
    "linear": lambda t: 1 - t,
    "cosine": lambda t: (1 + np.cos(np.pi * t)) / 2,
    "sqrt": lambda t: 1 - np.sqrt(t),
}


def part_theorem():
    rng = np.random.default_rng(0)
    out = {"identity": [], "roundtrip": [], "notes": {}}
    worst_id, worst_rt = 0.0, 0.0
    for k in (1, 2, 4, 9, 12, 20, 64):
        for name, f in FAMILIES.items():
            t = np.arange(1, k + 1) / (k + 1)
            w = f(t)
            c = c_from_w(w)
            th0 = rng.normal(size=11)
            g = rng.normal(size=(k, 11))
            e1 = np.abs(merge_direct(th0, g, c) - merge_as_decay(th0, g, w)).max()
            e2 = np.abs(w_from_c(c) - w).max()
            worst_id = max(worst_id, e1)
            worst_rt = max(worst_rt, e2)
            assert c.min() >= -1e-15 and abs(c.sum() - 1) < 1e-14
            out["identity"].append({"k": k, "family": name, "max_abs_err": e1, "c_min": c.min(), "c_sum": c.sum()})
    out["worst_identity_err"] = worst_id
    out["worst_roundtrip_err"] = worst_rt
    # 단조가 아니면 음의 가중치
    w_bad = np.array([0.9, 0.5, 0.7, 0.2])
    out["notes"]["non_monotone_w"] = {"w": w_bad.tolist(), "c": c_from_w(w_bad).tolist(), "c_min": float(c_from_w(w_bad).min())}
    # w_1 < 1이면 기준 체크포인트 θ_n에 가중치가 남는다. w_k > 0이면 마지막 체크포인트에도.
    w_ok = np.array([0.8, 0.5, 0.3, 0.1])
    out["notes"]["base_weight"] = {"w": w_ok.tolist(), "c0": float(c_from_w(w_ok)[0]), "ck": float(c_from_w(w_ok)[-1])}
    # w가 0까지 내려가면(w_k = 0) 마지막 체크포인트의 가중치가 0
    w_zero = np.array([0.75, 0.5, 0.25, 0.0])
    out["notes"]["decay_to_zero"] = {"w": w_zero.tolist(), "c": c_from_w(w_zero).tolist()}
    save("theorem", out)
    print("theorem: 항등식 최대 오차 %.2e, 왕복 %.2e" % (worst_id, worst_rt))
    print(" 비단조 w:", w_bad, "-> c_min", c_from_w(w_bad).min())
    return out


# ------------------------------------------------------------------ 그림 2
# 논문 그림 2의 막대 위 숫자(PDF 텍스트에서 추출, 체크포인트 0..9)
FIG2_READ = {
    "ema": [0.126, 0.033, 0.041, 0.052, 0.065, 0.082, 0.103, 0.130, 0.163, 0.206],
    "linear": [0.100] * 10,
    "cosine": [0.024, 0.071, 0.111, 0.139, 0.155, 0.155, 0.139, 0.111, 0.071, 0.024],
    "sqrt": [0.316, 0.131, 0.101, 0.085, 0.075, 0.067, 0.062, 0.058, 0.054, 0.051],
}


def part_fig2():
    out = {}
    k = 9
    t = np.arange(1, k + 1) / (k + 1)
    for name, f in FAMILIES.items():
        c = c_from_w(f(t))
        read = np.array(FIG2_READ[name])
        d = np.abs(np.round(c, 3) - read)
        out[name] = {"c_computed": np.round(c, 4).tolist(), "c_read": read.tolist(), "max_abs_diff_after_round3": float(d.max())}
        print("fig2", name, "최대 차이(3자리 반올림 뒤)", d.max())
    # 곡률(볼록·오목)의 수학적 정의
    tt = np.linspace(0.05, 0.95, 19)
    h = 1e-4
    out["curvature"] = {}
    for name, f in FAMILIES.items():
        d2 = (f(tt + h) - 2 * f(tt) + f(tt - h)) / h ** 2
        out["curvature"][name] = {"min_second_derivative": float(d2.min()), "max_second_derivative": float(d2.max())}
        print(" w''(t) 범위", name, "%.3f ~ %.3f" % (d2.min(), d2.max()))
    save("fig2", out)
    return out


# ------------------------------------------------------------------ 계단 근사
def part_stairs():
    out = {}
    ks = [4, 8, 12, 16, 20]
    tt = np.linspace(0, 1, 200001)
    for name in ("linear", "cosine", "sqrt"):
        f = FAMILIES[name]
        mass_cont = float(np.trapz(f(tt), tt))
        rows = []
        for k in ks:
            t = np.arange(1, k + 1) / (k + 1)
            w = f(t)
            # 같은 길이 k 구간에 연속 감쇠를 놓았을 때(구간 중점) 대비
            mid = f((np.arange(1, k + 1) - 0.5) / k)
            rows.append({
                "k": k,
                "mean_w_merge": float(w.mean()),
                "mean_w_continuous": mass_cont,
                "mass_rel_err": float(w.mean() / mass_cont - 1),
                "w_last_merge": float(w[-1]),
                "max_abs_vs_midpoint_decay": float(np.abs(w - mid).max()),
                "c_last": float(c_from_w(w)[-1]),
                "c_0": float(c_from_w(w)[0]),
                "sum_c_sq": float((c_from_w(w) ** 2).sum()),
            })
        out[name] = rows
        for r in rows:
            print("stairs %-6s k=%2d  평균 w %.4f (연속 %.4f, 상대 %+.3f)  마지막 w %.4f  Σc² %.4f" % (
                name, r["k"], r["mean_w_merge"], r["mean_w_continuous"], r["mass_rel_err"], r["w_last_merge"], r["sum_c_sq"]))
    # 논문 표 3·4의 병합 창: 25B 토큰 간격, n개. 16.8M 토큰/스텝(2048 x 8192)이라 간격이 몇 스텝인지
    tok_step = 2048 * 8192
    out["steps_per_ckpt_25B"] = 25e9 / tok_step
    out["token_per_step"] = tok_step
    out["note_batch"] = "부록 A: 배치 2048, 최대 길이 8K -> 스텝당 16.8M 토큰(논문은 16M이라 적음)"
    print("체크포인트 간격 25B 토큰 = %.0f 스텝" % out["steps_per_ckpt_25B"])
    # 저장 용량 산술(식 없음): 16.3B 매개변수, bf16 2바이트(가중치만)와 fp32 4바이트
    n_par = 16.3e9
    n_ckpt = 10.2e12 / 25e9
    out["storage"] = {"params": n_par, "ckpt_per_25B_over_10.2T": n_ckpt,
                      "one_ckpt_GB_bf16": n_par * 2 / 1e9, "one_ckpt_GB_fp32": n_par * 4 / 1e9,
                      "offline_all_TB_bf16": n_ckpt * n_par * 2 / 1e12, "offline_all_TB_fp32": n_ckpt * n_par * 4 / 1e12,
                      "online_n12_GB_bf16": 12 * n_par * 2 / 1e9, "online_n16_GB_bf16": 16 * n_par * 2 / 1e9}
    print("저장 용량:", {k: round(v, 2) for k, v in out["storage"].items()})
    save("stairs", out)
    return out


# ------------------------------------------------------------------ 1차원 이차 모형
def affine_coeffs_const(u, N):
    """상수 학습률 η=1, 곡률 h=u. x_{t+1} = (1-u) x_t - ξ_t. x_N = a^N x_0 + sum_s B_s ξ_s."""
    a = 1 - u
    s = np.arange(N)
    return a ** N, -(a ** (N - 1 - s))


def affine_coeffs_decay(u, lrs):
    """학습률 수열 lrs(η_t, 상수 학습률 1 기준 배수). x_{t+1} = (1-η_t u) x_t - η_t ξ_t."""
    N = len(lrs)
    fac = 1 - lrs * u
    # alpha = prod fac, beta_s = -lrs_s * prod_{t>s} fac_t
    suffix = np.ones(N)
    suffix[:-1] = np.cumprod(fac[::-1])[::-1][1:]
    return float(np.prod(fac)), -lrs * suffix


def affine_coeffs_merge(u, c, m):
    """체크포인트를 m 스텝 간격으로 저장해 가중 평균. 반환 (alpha, beta(길이 N=k*m))."""
    k = len(c) - 1
    N = k * m
    a = 1 - u
    alpha = sum(c[j] * a ** (j * m) for j in range(k + 1))
    beta = np.zeros(N)
    for j in range(1, k + 1):
        s = np.arange(j * m)
        beta[: j * m] += c[j] * (-(a ** (j * m - 1 - s)))
    return alpha, beta


def part_quad():
    """곡률 h=u(η=1 단위), 잡음 분산 1, 창 k, 간격 m. x_n의 평균 μ0=1(편향)과 정상 분산 V0(잡음)을 따로 본다.
    반환 지표: 편향 계수 alpha(평균 잔여 비율)와 잡음 분산 / V0.
    """
    out = {"setup": "η=1, σ=1, 곡률 h=u. 상수 학습률의 정상 분산 V0 = 1/(u(2-u)). 닫힌 선형 재귀 계수만 쓰고 표본은 없음."}
    k, m = 12, 1500
    N = k * m
    # 감쇠: WSD의 1-sqrt, 0까지(논문 부록 C의 최종 학습률 0)
    tau = np.arange(N) / N
    lr_sqrt = 1 - np.sqrt(tau)
    lr_lin = 1 - tau
    t_ = np.arange(1, k + 1) / (k + 1)
    c_sqrt = c_from_w(FAMILIES["sqrt"](t_))
    c_mean = np.full(k + 1, 1 / (k + 1))
    c_cos = c_from_w(FAMILIES["cosine"](t_))
    c_ema = None
    rows = []
    for u in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 1.5, 1.9):
        V0 = 1 / (u * (2 - u))
        a_c, b_c = affine_coeffs_const(u, N)
        r = {"u": u, "N_u": N * u, "V0": V0}
        r["const_last"] = {"alpha": a_c, "var_ratio": float((b_c ** 2).sum() / V0 + a_c ** 2 * 0)}
        # 정상 분산에서 출발: 최종 분산 = alpha^2 V0 + sum beta^2 (σ=1)
        def var_final(alpha, beta):
            return float((alpha ** 2 * V0 + (beta ** 2).sum()) / V0)
        r["const_last"]["var_ratio"] = var_final(a_c, b_c)
        for name, lrs in (("decay_sqrt", lr_sqrt), ("decay_linear", lr_lin)):
            a, b = affine_coeffs_decay(u, lrs)
            r[name] = {"alpha": a, "var_ratio": var_final(a, b)}
        for name, c in (("merge_mean", c_mean), ("merge_sqrt", c_sqrt), ("merge_cos", c_cos)):
            a, b = affine_coeffs_merge(u, c, m)
            r[name] = {"alpha": a, "var_ratio": var_final(a, b)}
        rows.append(r)
        print("u=%-7g N·u=%-9.3g | 편향 α: 상수 %.3g, 감쇠(1-sqrt) %.3g, 병합(mean) %.3g, 병합(1-sqrt) %.3g | 분산/V0: 상수 %.3f, 감쇠 %.4f, 병합 mean %.4f, 병합 sqrt %.4f" % (
            u, N * u, r["const_last"]["alpha"], r["decay_sqrt"]["alpha"], r["merge_mean"]["alpha"], r["merge_sqrt"]["alpha"],
            r["const_last"]["var_ratio"], r["decay_sqrt"]["var_ratio"], r["merge_mean"]["var_ratio"], r["merge_sqrt"]["var_ratio"]))
    out["rows"] = rows
    out["k"], out["m"], out["N"] = k, m, N
    out["sum_c_sq"] = {"mean": float((c_mean ** 2).sum()), "sqrt": float((c_sqrt ** 2).sum()), "cos": float((c_cos ** 2).sum())}
    print("Σc²: mean %.4f, sqrt %.4f, cos %.4f (체크포인트가 서로 무상관일 때 병합 분산/V0)" % tuple(out["sum_c_sq"].values()))
    # 1차 근사(작은 N u): 편향 alpha ≈ 1 - u * (감쇠: sum lr_t, 병합: m * sum w_i)
    w_sq = FAMILIES["sqrt"](t_)
    out["first_order"] = {
        "decay_sqrt_sum_lr": float(lr_sqrt.sum()),
        "merge_sqrt_m_sum_w": float(m * w_sq.sum()),
        "rel_diff": float(m * w_sq.sum() / lr_sqrt.sum() - 1),
    }
    print("1차 근사(누적 학습률): 감쇠 %.1f vs 병합 %.1f (상대 %+.3f)" % (lr_sqrt.sum(), m * w_sq.sum(), out["first_order"]["rel_diff"]))
    save("quad", out)
    return out


# ------------------------------------------------------------------ 표
# 표 7(부록 E): WSD, WSM-EMA, WSM-mean, WSM-1sqrt
T7 = [
    ("General", "ARC-c", 88.8, 87.8, 88.1, 89.8),
    ("General", "ARC-e", 95.4, 93.7, 94.0, 94.5),
    ("General", "AGIEval", 53.2, 53.8, 54.4, 54.2),
    ("General", "OpenBookQA_fact", 89.2, 89.2, 92.2, 91.8),
    ("General", "BBH", 69.0, 70.0, 71.2, 71.0),
    ("General", "BBH-zh", 64.5, 65.3, 67.3, 66.5),
    ("General", "WorldSense", 50.4, 50.6, 51.9, 52.1),
    ("General", "PIQA", 78.6, 78.2, 78.5, 78.5),
    ("General", "HellaSwag", 69.6, 68.2, 69.9, 69.7),
    ("General", "KOR-Bench", 31.9, 33.7, 34.8, 34.6),
    ("Language", "race-middle", 85.7, 88.7, 88.8, 87.9),
    ("Language", "race-high", 81.9, 82.2, 84.2, 83.9),
    ("Language", "SQuAD2.0", 82.9, 81.6, 81.5, 81.3),
    ("Language", "TriviaQA_5shot", 58.8, 57.5, 59.8, 59.7),
    ("Language", "NQ_5shot", 29.8, 29.1, 30.4, 30.3),
    ("Language", "WinoGrande", 67.6, 66.7, 67.3, 66.6),
    ("Professional", "MMLU", 70.7, 71.2, 72.2, 72.1),
    ("Professional", "GPQA", 24.8, 30.8, 33.3, 30.8),
    ("Professional", "CMMLU", 79.6, 78.3, 79.2, 79.3),
    ("Professional", "MMLU-Pro", 43.3, 43.8, 45.2, 44.7),
    ("Professional", "SuperGPQA", 23.8, 24.3, 25.5, 25.7),
    ("Professional", "C-Eval", 78.5, 78.3, 80.9, 79.9),
    ("Math", "gsm8k", 83.6, 82.0, 82.6, 82.3),
    ("Math", "MATH", 48.3, 50.8, 50.0, 49.6),
    ("Math", "gaokao", 38.5, 47.3, 39.6, 48.4),
    ("Math", "gaokao2023en", 54.0, 49.1, 53.5, 53.0),
    ("Math", "gsm_plus", 71.5, 69.3, 71.4, 70.9),
    ("Math", "mgsm_zh", 72.0, 73.2, 73.2, 72.8),
    ("Math", "CMATH", 88.6, 88.4, 89.3, 89.2),
    ("Math", "MathBench", 57.6, 61.8, 60.3, 61.6),
    ("Math", "minerva_math", 16.9, 19.9, 20.6, 19.1),
    ("Math", "college_math", 38.9, 37.8, 38.3, 39.0),
    ("Math", "cn_middle_school_24", 62.4, 67.3, 68.3, 70.3),
    ("Code", "HumanEval", 79.9, 80.5, 81.7, 81.1),
    ("Code", "LiveCodeBench", 21.2, 20.3, 23.2, 22.7),
    ("Code", "HumanEval_plus", 75.0, 75.6, 77.4, 77.4),
    ("Code", "HumanEval_fim", 73.8, 69.3, 73.1, 73.9),
    ("Code", "HumanEval_cn", 74.4, 77.4, 75.0, 75.6),
    ("Code", "MBPP", 67.2, 65.0, 66.8, 66.8),
    ("Code", "MBPP_plus", 72.0, 70.6, 70.4, 70.6),
    ("Code", "CruxEval", 55.6, 54.8, 57.0, 57.4),
]
CATS = ["General", "Language", "Math", "Code", "Professional"]
# 표 1, 3 (열 순서: General, Language, Math, Code, Professional, Overall)
T1 = {"WSD": [69.06, 67.78, 57.49, 64.88, 53.46, 62.67], "WSM": [70.22, 68.67, 58.81, 65.58, 56.04, 63.95]}
T3 = {"decay_1sqrt": [69.06, 67.78, 57.49, 64.88, 53.46, 62.67],
      "EMA": [69.05, 67.64, 58.81, 64.19, 54.44, 63.01],
      "mean": [70.22, 68.67, 58.81, 65.58, 56.04, 63.95],
      "1sqrt": [70.27, 68.26, 59.65, 65.70, 55.42, 64.06]}
T4 = {"(5B,16)": [69.46, 79.95, 57.07, 64.68, 53.82, 63.63], "(10B,8)": [69.23, 80.00, 57.94, 64.39, 53.78, 63.78],
      "(20B,4)": [69.29, 80.29, 56.79, 63.87, 54.19, 63.36], "(40B,2)": [68.47, 79.83, 56.57, 63.59, 52.20, 62.77],
      "(80B,1)": [67.47, 64.98, 55.07, 61.69, 51.61, 60.33]}
# 논문 그림 10의 "+x pts" 표기(41개, 각 방식의 최고 체크포인트끼리), 부호 포함
FIG10 = {"ARC-c": 0.7, "ARC-e": -1.2, "AGIEval": 1.8, "OpenBookQA_fact": 1.8, "BBH": 3.0, "BBH-zh": 2.2, "WorldSense": 1.6, "PIQA": 0.7,
         "HellaSwag": 0.8, "KOR-Bench": 2.6, "race-middle": 1.0, "race-high": 2.1, "SQuAD2.0": -1.2, "TriviaQA_5shot": 1.4, "NQ_5shot": 1.0,
         "WinoGrande": 0.1, "MMLU": 1.1, "GPQA": 0.5, "CMMLU": 0.8, "C-Eval": 2.5, "MMLU-Pro": 2.1, "SuperGPQA": 1.4, "gsm8k": -0.1,
         "MATH": 2.7, "gaokao": 5.5, "gaokao2023en": 2.1, "gsm_plus": 0.7, "mgsm_zh": 2.8, "CMATH": 1.9, "MathBench": 0.5,
         "minerva_math": 2.2, "college_math": 1.1, "cn_middle_school_24": 5.0, "HumanEval": 2.4, "LiveCodeBench": 1.6, "HumanEval_plus": 3.0,
         "HumanEval_fim": -1.2, "HumanEval_cn": -0.6, "MBPP": -0.0, "MBPP_plus": -0.3, "CruxEval": 1.3}
# 표 8·9의 평균(SFT)
T2 = {"WSD": [81.12, 60.00, 61.43, 58.23, 63.21, 68.16, 62.90], "WSM": [84.78, 61.73, 62.28, 57.95, 64.94, 69.33, 64.07]}


def cat_means(col):
    d = {}
    for cat in CATS:
        v = [r[2 + col] for r in T7 if r[0] == cat]
        d[cat] = float(np.mean(v))
    d["Overall_task_mean"] = float(np.mean([r[2 + col] for r in T7]))
    d["Overall_cat_mean"] = float(np.mean([d[c] for c in CATS]))
    return d


def part_tables():
    out = {}
    names = ["WSD", "EMA", "mean", "1sqrt"]
    t7 = {n: cat_means(i) for i, n in enumerate(names)}
    out["table7_category_means"] = t7
    print("표 7에서 다시 계산한 범주 평균과 표 1/3의 값 대조 (범주 순서 General, Language, Math, Code, Professional, Overall)")
    cmp = {}
    for n, key in (("WSD", "decay_1sqrt"), ("EMA", "EMA"), ("mean", "mean"), ("1sqrt", "1sqrt")):
        rep = T3[key]
        mine = [t7[n][c] for c in CATS] + [t7[n]["Overall_task_mean"]]
        diff = [round(a - b, 3) for a, b in zip(mine, rep)]
        cmp[n] = {"reported": rep, "recomputed": [round(x, 3) for x in mine], "diff": diff, "overall_cat_mean": round(t7[n]["Overall_cat_mean"], 3)}
        print(" %-5s 보고 %s\n       재계산 %s\n       차이 %s | 범주 평균의 평균 %.3f" % (n, rep, [round(x, 2) for x in mine], diff, t7[n]["Overall_cat_mean"]))
    out["table3_vs_table7"] = cmp
    # 표 1: 상대 증가율
    rel = [round((b / a - 1) * 100, 2) for a, b in zip(T1["WSD"], T1["WSM"])]
    out["table1_rel_pct"] = rel
    out["table1_reported_rel"] = [1.68, 1.31, 2.30, 1.08, 4.83, 2.04]
    print("표 1 상대 증가율 재계산", rel, "보고 [1.68, 1.31, 2.30, 1.08, 4.83, 2.04]")
    # 표 1, 3, 4의 Overall이 범주 평균의 평균인지
    out["overall_vs_catmean"] = {}
    for label, d in (("table1", T1), ("table3", T3), ("table4", T4)):
        for k_, v in d.items():
            cm = float(np.mean(v[:5]))
            out["overall_vs_catmean"][f"{label}:{k_}"] = {"overall": v[5], "mean_of_5": round(cm, 3), "diff": round(v[5] - cm, 3)}
            print(" %s %-12s overall %.2f, 5범주 평균 %.3f, 차이 %+.3f" % (label, k_, v[5], cm, v[5] - cm))
    # 표 2 개별 평균 (표 8·9)
    # 표 9 추론: 10개 과제
    reasoning_wsd = [72.87, 76.41, 68.11, 51.32, 81.50, 37.00, 0.27, 48.53, 37.52, 69.38]
    reasoning_wsm = [73.97, 78.66, 70.93, 52.75, 82.92, 38.00, 56.68, 51.33, 37.52, 71.47]
    out["table9_reasoning"] = {
        "reported": [63.21, 64.94],
        "mean_of_10_WSD": float(np.mean(reasoning_wsd)), "mean_of_10_WSM": float(np.mean(reasoning_wsm)),
        "mean_of_9_WSD_excl_MultiLogiEval": float(np.mean(reasoning_wsd[:6] + reasoning_wsd[7:])),
        "mean_of_9_WSM_excl_MultiLogiEval": float(np.mean(reasoning_wsm[:6] + reasoning_wsm[7:])),
    }
    # 보고 평균이 무엇인지 찾기: Multi-LogiEval를 WSD 쪽에서 얼마로 가정하면 보고값 63.21이 나오는가
    base = sum(reasoning_wsd) - 0.27
    out["table9_reasoning"]["implied_MultiLogiEval_WSD_if_10_task_mean"] = 63.21 * 10 - base
    base2 = sum(reasoning_wsm) - 56.68
    out["table9_reasoning"]["implied_MultiLogiEval_WSM_if_10_task_mean"] = 64.94 * 10 - base2
    print("표 9 추론:", {k: round(v, 3) if isinstance(v, float) else v for k, v in out["table9_reasoning"].items()})
    # 표 9 언어(4과제)는 일치?
    lang_wsd = np.mean([84.38, 69.23, 82.93, 87.95]); lang_wsm = np.mean([87.18, 77.88, 84.65, 89.42])
    out["table9_language"] = {"WSD": float(lang_wsd), "WSM": float(lang_wsm), "reported": [81.12, 84.78]}
    # 표 2 Math = 과제 수 가중?
    mathw = lambda a, b, c: (a * 5 + b * 7 + c * 3) / 15
    out["table2_math_weighted"] = {"WSD": mathw(81.36, 64.33, 21.46), "WSM": mathw(82.25, 65.24, 22.10), "reported": [61.43, 62.28]}
    # 표 2 Overall: 여섯 열의 단순 평균
    out["table2_overall"] = {k_: {"mean_of_6": round(float(np.mean(v[:6])), 3), "reported": v[6]} for k_, v in T2.items()}
    out["table2_rel_pct"] = [round((b / a - 1) * 100, 2) for a, b in zip(T2["WSD"], T2["WSM"])]
    print("표 2 Math 과제 가중", out["table2_math_weighted"], "\n표 2 Overall 단순평균", out["table2_overall"])
    # 표 4: 병합 구간 80B, 간격별. Language 열 이상
    out["table4_language_col"] = {"table1_3_WSM_mean": 68.67, "table4_rows": {k_: v[1] for k_, v in T4.items()}}
    # 초록의 숫자
    d = {r[1]: r for r in T7}
    abs_claims = {}
    for b in ("MATH", "HumanEval", "MMLU-Pro"):
        r = d[b]
        abs_claims[b] = {
            "table7_rel_pct_EMA_mean_sqrt": [round((x / r[2] - 1) * 100, 2) for x in r[3:]],
            "table7_pts_EMA_mean_sqrt": [round(x - r[2], 2) for x in r[3:]],
            "fig10_pts": FIG10[b],
        }
    abs_claims["abstract"] = {"MATH": 3.5, "HumanEval": 2.9, "MMLU-Pro": 5.5}
    abs_claims["fig10_rel_pct_from_labels"] = {"MATH": 5.5, "HumanEval": 2.9, "MMLU-Pro": 4.8}
    out["abstract_claims"] = abs_claims
    print("초록 대조:", json.dumps(abs_claims, ensure_ascii=False))
    # 그림 10 평균: 모든 벤치마크 평균 이득
    v = np.array(list(FIG10.values()))
    out["fig10"] = {"n": len(v), "n_pos": int((v > 0).sum()), "n_neg": int((v < 0).sum()), "n_zero": int((v == 0).sum()),
                    "mean_pts": float(v.mean()), "median_pts": float(np.median(v))}
    print("그림 10 표기:", out["fig10"])
    save("tables", out)
    return out


# ------------------------------------------------------------------ 통계
def mcnemar_z(diff_correct, discordant):
    return diff_correct / math.sqrt(discordant)


def part_stats():
    out = {}
    names = ["WSD", "EMA", "mean", "1sqrt"]
    X = np.array([[r[2], r[3], r[4], r[5]] for r in T7])
    bench = [r[1] for r in T7]
    cats = [r[0] for r in T7]
    n = len(bench)
    out["n_bench"] = n
    for j, nm in ((1, "EMA"), (2, "mean"), (3, "1sqrt")):
        d = X[:, j] - X[:, 0]
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        sign = stats.binomtest(pos, pos + neg, 0.5).pvalue
        t = stats.ttest_1samp(d, 0)
        w = stats.wilcoxon(d)
        se = d.std(ddof=1) / math.sqrt(n)
        ci = (d.mean() - stats.t.ppf(0.975, n - 1) * se, d.mean() + stats.t.ppf(0.975, n - 1) * se)
        out[f"{nm}_minus_WSD"] = {"mean": float(d.mean()), "median": float(np.median(d)), "sd": float(d.std(ddof=1)), "pos": pos, "neg": neg,
                                  "sign_p": float(sign), "t": float(t.statistic), "t_p": float(t.pvalue), "wilcoxon_p": float(w.pvalue),
                                  "ci95": [float(ci[0]), float(ci[1])]}
        print("%-5s - WSD: 평균 %+.3f (95%% CI %+.2f~%+.2f) 중앙값 %+.2f SD %.2f, 승 %d 패 %d, 부호 p=%.2g, t p=%.2g, Wilcoxon p=%.2g" % (
            nm, d.mean(), ci[0], ci[1], np.median(d), d.std(ddof=1), pos, neg, sign, t.pvalue, w.pvalue))
    # 병합 방식끼리(같은 이론의 다른 가중): 벤치마크 수준의 잡음 척도
    d_ms = X[:, 2] - X[:, 3]
    d_me = X[:, 2] - X[:, 1]
    d_wm = X[:, 2] - X[:, 0]
    out["mean_minus_sqrt"] = {"mean": float(d_ms.mean()), "sd": float(d_ms.std(ddof=1)), "abs_median": float(np.median(np.abs(d_ms))),
                              "n_abs_gt_1": int((np.abs(d_ms) > 1).sum()), "max_abs": float(np.abs(d_ms).max()), "argmax": bench[int(np.abs(d_ms).argmax())]}
    out["mean_minus_ema"] = {"mean": float(d_me.mean()), "sd": float(d_me.std(ddof=1))}
    out["mean_minus_WSD_abs_median"] = float(np.median(np.abs(d_wm)))
    print("mean - 1sqrt: 평균 %+.3f, SD %.2f, |차이| 중앙값 %.2f, |차이|>1점 %d/%d, 최대 %s %.1f" % (
        d_ms.mean(), d_ms.std(ddof=1), np.median(np.abs(d_ms)), (np.abs(d_ms) > 1).sum(), n, out["mean_minus_sqrt"]["argmax"], np.abs(d_ms).max()))
    print("mean - WSD: |차이| 중앙값 %.2f, SD %.2f" % (np.median(np.abs(d_wm)), d_wm.std(ddof=1)))
    # 범주별 이득과 GPQA, gaokao 기여
    contrib = {}
    for cat in CATS:
        idx = [i for i, c in enumerate(cats) if c == cat]
        dd = d_wm[idx]
        contrib[cat] = {"n": len(idx), "mean_gain_mean_merge": float(dd.mean()),
                        "max_item": bench[idx[int(dd.argmax())]], "max_item_gain": float(dd.max()),
                        "max_item_share_of_sum": float(dd.max() / dd.sum()) if dd.sum() != 0 else None,
                        "mean_gain_without_max": float((dd.sum() - dd.max()) / (len(idx) - 1))}
        print(" %-12s n=%2d 평균 이득 %+.2f (최대 %s %+.1f, 합의 %.0f%%; 최대 제외 평균 %+.2f)" % (
            cat, len(idx), dd.mean(), contrib[cat]["max_item"], dd.max(), 100 * (contrib[cat]["max_item_share_of_sum"] or 0),
            contrib[cat]["mean_gain_without_max"]))
    out["category_contrib"] = contrib
    # 전체 평균 이득에서 GPQA와 gaokao
    tot = d_wm.sum()
    for b in ("GPQA", "gaokao", "cn_middle_school_24"):
        i = bench.index(b)
        print(" 전체 41개 이득 합 %.1f 중 %s %+.1f (%.0f%%)" % (tot, b, d_wm[i], 100 * d_wm[i] / tot))
    out["overall_gain_mean_merge"] = float(d_wm.mean())
    out["overall_gain_excluding_GPQA_gaokao"] = float(np.delete(d_wm, [bench.index("GPQA"), bench.index("gaokao")]).mean())
    out["overall_gain_median"] = float(np.median(d_wm))
    print("전체 평균 이득(mean 병합) %+.3f, GPQA·gaokao 제외 %+.3f, 중앙값 %+.2f" % (d_wm.mean(), out["overall_gain_excluding_GPQA_gaokao"], np.median(d_wm)))

    # 벤치마크 표본 크기: 값이 k/n 꼴인가 (논문에 n은 없음. 공개 표준 크기를 가정해 일치 여부만 본다)
    def consistent(vals, nn, tol=0.051):
        return [abs(round(v * nn / 100) * 100 / nn - v) <= tol for v in vals]
    n_check = {"HumanEval": 164, "HumanEval_plus": 164, "GPQA": 198}
    chk = {}
    for b, nn in n_check.items():
        i = bench.index(b)
        vals = X[i].tolist()
        chk[b] = {"n_assumed": nn, "values": vals, "counts": [round(v * nn / 100, 2) for v in vals], "consistent_with_k_over_n": consistent(vals, nn)}
        print(" %s n=%d 정수 개수 %s 일치 %s" % (b, nn, chk[b]["counts"], chk[b]["consistent_with_k_over_n"]))
    out["n_consistency"] = chk
    # McNemar: 차이 d문항, 불일치쌍 D에 따른 z
    mc = {}
    for b, nn, dcount in (("GPQA", 198, 17), ("HumanEval", 164, 3), ("HumanEval_plus", 164, 4)):
        mc[b] = {"n": nn, "net_correct_gain": dcount, "z_by_discordant": {}}
        for D in (dcount, 2 * dcount, 3 * dcount, 5 * dcount):
            z = dcount / math.sqrt(D)
            mc[b]["z_by_discordant"][D] = {"z": z, "p_two_sided": float(2 * stats.norm.sf(z))}
        print(" McNemar", b, {D: round(v["z"], 2) for D, v in mc[b]["z_by_discordant"].items()})
    out["mcnemar"] = mc
    # 표본 오차(비짝 이항, 상한): 범주 평균의 SE는 알려진 n이 없어 계산하지 않고, 대표 벤치마크만
    def binom_se(p, nn): return math.sqrt(p * (1 - p) / nn) * 100
    se = {b: {"p": X[bench.index(b), 0], "n": nn, "se_pts": binom_se(X[bench.index(b), 0] / 100, nn),
              "se_diff_unpaired_pts": math.sqrt(2) * binom_se(X[bench.index(b), 0] / 100, nn)} for b, nn in n_check.items()}
    out["binom_se"] = se
    print(" 이항 표준오차(비짝 차이, 상한)", {b: round(v["se_diff_unpaired_pts"], 2) for b, v in se.items()})
    # 선택 편향: 후보 m개 중 최고를 고르면 평균적으로 얼마나 부풀어 보이나 (표준정규 최댓값의 기댓값)
    def emax(m, rho):
        # 등상관 rho인 m개 표준정규의 최댓값 기댓값 근사: sqrt(1-rho) * E[max of m iid]
        from scipy.integrate import quad
        f = lambda x: m * x * stats.norm.pdf(x) * stats.norm.cdf(x) ** (m - 1)
        e, _ = quad(f, -8, 8)
        return math.sqrt(1 - rho) * e
    sel = {m: {rho: emax(m, rho) for rho in (0.0, 0.5, 0.8)} for m in (1, 4, 16, 64)}
    out["expected_max_sigma_units"] = sel
    print(" 최댓값 기댓값(σ 단위, 후보 수 m, 상관 ρ):", {m: {r: round(v, 2) for r, v in d.items()} for m, d in sel.items()})
    save("stats", out)
    return out


# ------------------------------------------------------------------ 그림 4 읽기
FIG4_PANELS = {
    # 패널: (x 눈금 100B, 500B의 pt 좌표, 마커 x 범위, 범례 색 -> 병합 개수)
    "mean": ((120.08, 234.34), (95, 245), {(0.58, 0.77, 0.874): 2, (0.417, 0.681, 0.838): 8, (0.291, 0.595, 0.789): 12, (0.179, 0.493, 0.735): 16, (0.09, 0.393, 0.671): 20}),
    "sqrt": ((254.4, 382.94), (245, 393), {(0.987, 0.541, 0.416): 4, (0.972, 0.367, 0.259): 8, (0.89, 0.186, 0.153): 12, (0.736, 0.08, 0.101): 16}),
    "ema": ((403.01, 531.55), (393, 545), {(0.711, 0.711, 0.71): 4, (0.552, 0.552, 0.552): 8, (0.408, 0.408, 0.408): 12, (0.251, 0.251, 0.251): 16}),
}
FIG4_LEGEND_TOK = {"mean": 374.5, "sqrt": 100 + (258.8 - 254.4) / (382.94 - 254.4) * 400, "ema": 100 + (495.7 - 403.01) / (531.55 - 403.01) * 400}  # 범례 마커의 토큰 환산 위치
Y61, Y64 = 174.34, 81.7  # y 눈금 61.0, 64.0의 pt 좌표(세 패널이 y축 공유)


def part_fig4():
    import collections
    import pymupdf
    doc = pymupdf.open(os.path.join(HERE, "..", "paper", "paper.pdf"))
    pg = doc[9]
    pts = collections.defaultdict(list)
    legend = set()
    for x in pg.get_drawings():
        col = tuple(round(v, 3) for v in (x.get("fill") or ()))
        if x["type"] == "fs" and len(x["items"]) == 8 and x["rect"].width < 6 and col:
            r = x["rect"]
            pts[col].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    out = {}
    for panel, ((x100, x500), (xlo, xhi), cmap) in FIG4_PANELS.items():
        out[panel] = {}
        for col, n in cmap.items():
            # 색 부동소수 오차 허용: 반올림 키로 매칭
            key = [k for k in pts if all(abs(a - b) < 0.002 for a, b in zip(k, col))]
            allp = [p for k in key for p in pts[k]]
            allp = [p for p in allp if xlo <= p[0] <= xhi]
            # 범례 마커(곡선의 데이터가 아님)는 y가 범례 영역(150 이하의 x 범위 밖)에서 걸러지지 않으므로 토큰 x가 25B 격자에서 벗어난 것을 제외
            data = []
            for x, y in allp:
                tok = 100 + (x - x100) / (x500 - x100) * 400
                acc = 61.0 + (Y61 - y) / (Y61 - Y64) * 3.0
                data.append((tok, acc))
            data.sort()
            # 25B 격자에서 0.5B 이상 벗어난 점(범례)을 제거
            data = [(t, a) for t, a in data if abs(t / 25 - round(t / 25)) < 0.04 and abs(t - FIG4_LEGEND_TOK[panel]) > 1]
            out[panel][str(n)] = [(round(t, 1), round(a, 3)) for t, a in data]
    res = {"series": out, "calibration": "y 눈금 61.0=174.34pt, 64.0=81.70pt; x 눈금은 패널마다 100B, 500B"}
    # 요약
    summ = {}
    for panel, ser in out.items():
        for n, v in ser.items():
            if not v:
                continue
            t, a = zip(*v)
            i = int(np.argmax(a))
            summ[f"{panel}_{n}"] = {"n_points": len(v), "tok_first": t[0], "tok_last": t[-1], "max_acc": a[i], "tok_at_max": t[i], "last_acc": a[-1]}
            print("fig4 %-5s merge %-2s 점 %2d 구간 %5.0f-%5.0fB 최대 %.2f (@%.0fB) 마지막 %.2f" % (panel, n, len(v), t[0], t[-1], a[i], t[i], a[-1]))
    res["summary"] = summ
    res["table3_max"] = {"mean": 63.95, "sqrt": 64.06, "ema": 63.01}
    for panel in out:
        mx = max(v["max_acc"] for k, v in summ.items() if k.startswith(panel + "_"))
        res.setdefault("panel_max", {})[panel] = mx
        print("패널 최대 %s: 읽은 %.2f, 표 3 %.2f" % (panel, mx, res["table3_max"][panel]))
    save("fig4", res)
    return res


def part_fig3():
    import collections
    import pymupdf
    doc = pymupdf.open(os.path.join(HERE, "..", "paper", "paper.pdf"))
    pg = doc[7]
    mk = collections.defaultdict(list)
    for x in pg.get_drawings():
        col = tuple(round(v, 3) for v in (x.get("fill") or ()))
        if x["type"] == "fs" and len(x["items"]) == 8 and x["rect"].width < 6 and x["rect"].x1 < 225 and x["rect"].y1 < 172 and col:
            r = x["rect"]
            mk[col].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    names = {(1.0, 0.0, 0.0): "WSD", (0.502, 0.502, 0.502): "before_merge", (0.58, 0.77, 0.874): "merge8", (0.377, 0.653, 0.822): "merge12",
             (0.216, 0.529, 0.754): "merge16", (0.09, 0.393, 0.671): "merge20"}
    out = {}
    for col, v in mk.items():
        v.sort()
        out[names[col]] = [(round(100 + (x - 112.41) / (219.82 - 112.41) * 400, 1), round(59 + (162.37 - y) / (162.37 - 75.33) * 5, 3)) for x, y in v]
    # 표 1의 WSD 62.67와 WSM 63.95를 읽은 값과 대조
    res = {"series": out}
    res["WSD_max"] = max(a for t, a in out["WSD"])
    res["merge_max"] = {k: max(a for t, a in v) for k, v in out.items() if k.startswith("merge")}
    at = {}
    for k, v in out.items():
        d = dict(v)
        at[k] = {t: d.get(float(t)) for t in (200, 300, 400, 500)}
    # 같은 토큰 위치에서 WSD(400B에서 감쇠 종료)와 병합 비교는 400B만 가능
    res["at_400B"] = {k: next((a for t, a in v if abs(t - 400) < 1), None) for k, v in out.items()}
    # WSD 곡선과 병합 전 곡선의 궤적
    res["WSD_curve"] = out["WSD"]
    res["before_merge_last"] = out["before_merge"][-1]
    print("그림 3(Overall): WSD 최대 %.2f(표 1 62.67), 병합 최대 %s" % (res["WSD_max"], {k: round(v, 2) for k, v in res["merge_max"].items()}))
    print(" 400B에서: ", {k: (None if v is None else round(v, 2)) for k, v in res["at_400B"].items()})
    print(" WSD 곡선:", [(int(t), round(a, 2)) for t, a in out["WSD"]])
    print(" 병합 전 곡선(상수 학습률):", [(int(t), round(a, 2)) for t, a in out["before_merge"]])
    # 병합 이득의 분해: (병합 최대 - 병합 전 같은 위치)와 (WSD 최종 - 병합 전 400B)
    bm = dict(out["before_merge"])
    res["decomposition_400B"] = {"before_merge_400B": bm.get(400.0), "WSD_400B": dict(out["WSD"]).get(400.0),
                                 "merge16_400B": dict(out["merge16"]).get(400.0), "merge12_400B": dict(out["merge12"]).get(400.0),
                                 "merge8_400B": dict(out["merge8"]).get(400.0)}
    print(" 400B 분해:", res["decomposition_400B"])
    def step_sd(v):
        a = np.array([x for _, x in v])
        return float(np.diff(a).std(ddof=1) / math.sqrt(2))
    res["step_noise_sd"] = {k: step_sd(v) for k, v in out.items() if len(v) > 4}
    print(" 인접 체크포인트 차이로 본 잡음 SD(차이의 SD/√2):", {k: round(v, 2) for k, v in res["step_noise_sd"].items()})
    save("fig3", res)
    return res


# ------------------------------------------------------------------ SFT 표 8·9
SFT = {  # (대범주, 소범주): [(과제, WSD, WSM)], 보고 평균 (WSD, WSM)
    ("Knowledge", "Basic"): ([("ARC-c", 90.85, 89.49), ("BoolQ", 84.80, 85.38), ("GaokaoBench", 75.70, 79.95), ("AGIEval", 61.87, 65.22), ("NQ", 25.4, 26.43), ("TriviaQA", 53.93, 55.52)], (65.42, 67.00)),
    ("Knowledge", "Professional"): ([("C-Eval", 76.37, 77.87), ("CMMLU", 76.13, 76.78), ("MMLU", 72.76, 74.59), ("MMLU-Pro", 46.09, 49.67), ("GPQA", 29.55, 33.4), ("SuperGPQA", 26.50, 26.43)], (54.57, 56.46)),
    ("Code", "Completion"): ([("HumanEval", 85.90, 86.20), ("HumanEval_plus", 81.10, 80.95), ("HumanEval_cn", 78.20, 76.07), ("CruxEval", 59.69, 58.88), ("Multiple", 66.14, 64.75), ("HumanEvalFix", 63.01, 62.50)], (72.34, 71.56)),
    ("Code", "Generation"): ([("MBPP", 81.03, 81.97), ("MBPP_plus", 73.02, 71.43), ("LiveCodeBench", 31.31, 33.31), ("BigCodeBench", 33.77, 33.16), ("CodeForces", 19.60, 18.07), ("Bird-SQL", 25.95, 28.10)], (44.11, 44.34)),
    ("Math", "Elementary"): ([("CMATH", 93.08, 93.99), ("gsm8k", 87.34, 87.79), ("cn_middle_school_24", 72.28, 73.27), ("mgsm_zh", 76.80, 78.25), ("gsm_plus", 77.28, 77.93)], (81.36, 82.25)),
    ("Math", "Intermediate"): ([("MATH", 74.24, 77.08), ("MathBench", 74.72, 75.74), ("college_math", 43.57, 43.52), ("gaokao", 64.17, 60.77), ("minerva_math", 55.74, 57.31), ("gaokao2023en", 63.12, 65.19), ("MATH500", 74.75, 77.05)], (64.33, 65.24)),
    ("Math", "Advanced"): ([("OlympiadBench", 41.89, 41.93), ("AIME2024", 11.04, 11.67), ("AIME2025", 11.46, 12.71)], (21.46, 22.10)),
    ("Language", "Language"): ([("C3", 84.38, 87.18), ("WSC", 69.23, 77.88), ("race-high", 82.93, 84.65), ("race-middle", 87.95, 89.42)], (81.12, 84.78)),
    ("Reason", "Reason"): ([("bbh", 72.87, 73.97), ("drop", 76.41, 78.66), ("hellaswag", 68.11, 70.93), ("ocnli", 51.32, 52.75), ("piqa", 81.50, 82.92), ("ProntoQA", 37.00, 38.00), ("Multi-LogiEval", 0.27, 56.68), ("MuSR", 48.53, 51.33), ("korbench", 37.52, 37.52), ("bbh-zh", 69.38, 71.47)], (63.21, 64.94)),
    ("Agent", "Tool-use"): ([("teval_v2_en", 84.4, 86.16), ("teval_v2_zh", 83.49, 84.72), ("BFCL_AST", 79.35, 78.30), ("BFCL-Live", 68.33, 71.39), ("NEXUS", 30.51, 29.21)], (69.22, 69.96)),
    ("Agent", "Instruction"): ([("IFEval", 71.9, 75.71), ("alignbench", 59.10, 59.80)], (65.5, 67.75)),
}


def part_sft():
    out = {"subcat": {}}
    alld = []
    for (cat, sub), (rows, rep) in SFT.items():
        a = np.mean([r[1] for r in rows]); b = np.mean([r[2] for r in rows])
        out["subcat"][f"{cat}/{sub}"] = {"n": len(rows), "recomputed": [round(float(a), 2), round(float(b), 2)], "reported": list(rep),
                                         "diff": [round(float(a) - rep[0], 3), round(float(b) - rep[1], 3)]}
        print(" %-22s n=%2d 재계산 %.2f/%.2f 보고 %.2f/%.2f" % (f"{cat}/{sub}", len(rows), a, b, rep[0], rep[1]))
        alld += [(r[0], r[1], r[2]) for r in rows]
    n_tasks = {}
    for (cat, sub), (rows, rep) in SFT.items():
        n_tasks[cat] = n_tasks.get(cat, 0) + len(rows)
    out["n_tasks_by_cat"] = n_tasks
    out["n_tasks_total"] = sum(n_tasks.values())
    # 표 2: 대범주 평균(소범주 단순 평균 또는 과제 가중)과 Overall(과제 수 가중)
    cats = ["Language", "Knowledge", "Math", "Code", "Reason", "Agent"]
    res = {}
    for ci, who in ((0, "WSD"), (1, "WSM")):
        tot, cnt = 0, 0
        rows_ = {}
        for cat in cats:
            subs = [(len(rows), rep[ci], np.mean([r[1 + ci] for r in rows])) for (c, s), (rows, rep) in SFT.items() if c == cat]
            w_task = sum(n * m for n, _, m in subs) / sum(n for n, _, m in subs)
            w_sub = float(np.mean([rep_ for _, rep_, _ in subs]))
            rows_[cat] = {"task_weighted": round(float(w_task), 3), "sub_mean_of_reported": round(w_sub, 3), "reported_T2": T2[who][cats.index(cat)]}
            tot += w_task * sum(n for n, _, _ in subs); cnt += sum(n for n, _, _ in subs)
        res[who] = {"cats": rows_, "overall_task_weighted": round(float(tot / cnt), 3), "reported_overall": T2[who][6]}
        print(" 표 2", who, "과제 수 가중 Overall %.3f (보고 %.2f), 60과제 단순평균 %.3f" % (tot / cnt, T2[who][6], np.mean([r[1 + ci] for r in alld])))
        res[who]["overall_simple_task_mean"] = round(float(np.mean([r[1 + ci] for r in alld])), 3)
    out["table2"] = res
    d = np.array([r[2] - r[1] for r in alld])
    out["paired_60"] = {"n": len(d), "mean": float(d.mean()), "median": float(np.median(d)), "pos": int((d > 0).sum()), "neg": int((d < 0).sum()),
                        "sign_p": float(stats.binomtest(int((d > 0).sum()), int((d != 0).sum()), 0.5).pvalue),
                        "wilcoxon_p": float(stats.wilcoxon(d).pvalue), "t_p": float(stats.ttest_1samp(d, 0).pvalue)}
    # Multi-LogiEval 제외(0.27 이상치)
    keep = [i for i, r in enumerate(alld) if r[0] != "Multi-LogiEval"]
    d2 = d[keep]
    out["paired_59_excl_MultiLogiEval"] = {"n": len(d2), "mean": float(d2.mean()), "pos": int((d2 > 0).sum()), "neg": int((d2 < 0).sum()),
                                           "sign_p": float(stats.binomtest(int((d2 > 0).sum()), int((d2 != 0).sum()), 0.5).pvalue),
                                           "wilcoxon_p": float(stats.wilcoxon(d2).pvalue)}
    print(" 60과제 짝 비교", out["paired_60"])
    print(" Multi-LogiEval 제외", out["paired_59_excl_MultiLogiEval"])
    # 표 9 추론 평균이 어떤 식으로도 안 맞음
    save("sft", out)
    return out


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    parts = {"theorem": part_theorem, "fig2": part_fig2, "stairs": part_stairs, "quad": part_quad, "tables": part_tables, "fig4": part_fig4, "fig3": part_fig3, "sft": part_sft, "stats": part_stats}
    if part == "all":
        for p in parts.values():
            p()
    else:
        parts[part]()
