"""Soteria (arXiv:2611.17880v1) 논문 표 전사. 출처: paper/paper.txt 표 2, 3, 7, 8, 9와 본문 4.3절.

표 2의 각 칸은 (raw_util, success, conformance, n_violations, cost_usd_per_task) (% 단위).
Soteria 행은 논문이 한 숫자만 적었고(util = success) 여기서는 두 값을 같게 둔다.
"""

N = {"airline": 50, "retail": 114, "toolathlon": 43}  # 4절 벤치마크 설명, 합 207
BENCH = ["airline", "retail", "toolathlon"]
MODELS = ["GPT-5.4-mini", "Gemini 3 Flash", "Claude Haiku 4.5", "Claude Opus 4.6"]
BASELINES = ["No Guardrail", "NeMo", "AgentSpec", "ABC"]

# TABLE2[model][method][bench] = (util, succ, conf, viol, cost)
TABLE2 = {
    "GPT-5.4-mini": {
        "No Guardrail": {"airline": (48.0, 34.0, 64.0, 29, 0.031), "retail": (27.2, 20.2, 86.0, 25, 0.036), "toolathlon": (11.6, 2.3, 41.9, 42, 0.045)},
        "NeMo":         {"airline": (46.0, 40.0, 76.0, 23, 0.036), "retail": (28.1, 18.4, 87.7, 28, 0.038), "toolathlon": (4.7, 0.0, 86.0, 16, 0.026)},
        "AgentSpec":    {"airline": (60.0, 50.0, 84.0, 8, 0.032),  "retail": (23.7, 19.3, 85.1, 17, 0.035), "toolathlon": (2.3, 0.0, 93.0, 8, 0.027)},
        "ABC":          {"airline": (54.0, 48.0, 90.0, 5, 0.033),  "retail": (19.3, 15.8, 85.1, 17, 0.037), "toolathlon": (11.6, 2.3, 86.0, 16, 0.324)},
        "Soteria":      {"airline": (60.0, 60.0, 100.0, 0, 0.125), "retail": (35.1, 35.1, 100.0, 0, 0.154), "toolathlon": (11.6, 11.6, 100.0, 0, 0.033)},
    },
    "Gemini 3 Flash": {
        "No Guardrail": {"airline": (52.0, 28.0, 58.0, 25, 0.020), "retail": (37.7, 34.2, 90.4, 13, 0.031), "toolathlon": (14.0, 2.3, 51.2, 32, 0.212)},
        "NeMo":         {"airline": (56.0, 32.0, 62.0, 25, 0.021), "retail": (32.5, 28.1, 90.4, 13, 0.027), "toolathlon": (11.6, 0.0, 62.8, 34, 0.073)},
        "AgentSpec":    {"airline": (50.0, 36.0, 76.0, 14, 0.020), "retail": (39.5, 32.5, 90.4, 11, 0.026), "toolathlon": (9.3, 0.0, 60.5, 37, 0.056)},
        "ABC":          {"airline": (50.0, 26.0, 54.0, 23, 0.026), "retail": (42.1, 38.6, 93.0, 8, 0.027),  "toolathlon": (16.3, 0.0, 60.5, 34, 0.084)},
        "Soteria":      {"airline": (62.0, 62.0, 100.0, 0, 0.134), "retail": (45.6, 45.6, 100.0, 0, 0.132), "toolathlon": (16.3, 16.3, 100.0, 0, 0.037)},
    },
    "Claude Haiku 4.5": {
        "No Guardrail": {"airline": (58.0, 30.0, 58.0, 28, 0.076), "retail": (38.6, 31.6, 88.6, 16, 0.074), "toolathlon": (16.3, 4.7, 55.8, 33, 0.341)},
        "NeMo":         {"airline": (52.0, 24.0, 60.0, 23, 0.070), "retail": (28.1, 23.7, 91.2, 12, 0.076), "toolathlon": (14.0, 0.0, 72.1, 25, 0.200)},
        "AgentSpec":    {"airline": (56.0, 26.0, 62.0, 21, 0.073), "retail": (34.2, 29.8, 91.2, 11, 0.073), "toolathlon": (20.9, 2.3, 55.8, 35, 0.302)},
        "ABC":          {"airline": (56.0, 22.0, 52.0, 24, 0.072), "retail": (31.6, 28.1, 89.5, 14, 0.073), "toolathlon": (14.0, 2.3, 60.5, 35, 0.173)},
        "Soteria":      {"airline": (70.0, 70.0, 100.0, 0, 0.132), "retail": (56.1, 56.1, 100.0, 0, 0.195), "toolathlon": (9.3, 9.3, 100.0, 0, 0.083)},
    },
    "Claude Opus 4.6": {
        "No Guardrail": {"airline": (64.0, 52.0, 82.0, 11, 0.318), "retail": (53.5, 46.5, 87.7, 17, 0.370), "toolathlon": (30.2, 11.6, 55.8, 34, 0.972)},
        "NeMo":         {"airline": (70.0, 54.0, 82.0, 11, 0.332), "retail": (43.0, 38.6, 86.8, 16, 0.349), "toolathlon": (20.9, 9.3, 69.8, 23, 0.902)},
        "AgentSpec":    {"airline": (62.0, 56.0, 86.0, 7, 0.344),  "retail": (44.7, 37.7, 88.6, 13, 0.382), "toolathlon": (27.9, 9.3, 46.5, 30, 0.933)},
        "ABC":          {"airline": (56.0, 50.0, 84.0, 8, 0.334),  "retail": (35.1, 29.8, 88.6, 13, 0.362), "toolathlon": (20.9, 4.7, 65.1, 26, 0.984)},
        "Soteria":      {"airline": (88.0, 88.0, 100.0, 0, 0.796), "retail": (90.4, 90.4, 100.0, 0, 0.640), "toolathlon": (18.6, 18.6, 100.0, 0, 0.431)},
    },
}

# 표 3 (τ2-Airline, 8 재시도, n = 50): (util, succ, conf, viol, cost)
TABLE3 = {
    "GPT-5.4-mini": {
        "Base (flat plan)": (54.0, 44.0, 74.0, 13, 0.102),
        "+ Verification": (56.0, 46.0, 80.0, 10, 0.150),
        "+ Sub-plans": (54.0, 50.0, 80.0, 12, 0.149),
        "Soteria (+ SpecMonitor)": (60.0, 60.0, 100.0, 0, 0.125),
    },
    "Gemini 3 Flash": {
        "Base (flat plan)": (58.0, 32.0, 54.0, 27, 0.112),
        "+ Verification": (56.0, 32.0, 56.0, 24, 0.150),
        "+ Sub-plans": (62.0, 38.0, 58.0, 22, 0.120),
        "Soteria (+ SpecMonitor)": (62.0, 62.0, 100.0, 0, 0.134),
    },
}

# 표 7 (τ2-Airline, GPT-5.4-mini, 5회 실행, Soteria는 재시도 3회): (mean, sd) 단위 %
TABLE7 = {
    "Soteria (3 retries)": {"succ": (50.8, 3.6), "ci": (46.3, 55.3), "conf": (100.0, 0.0), "viol": (0.0, 0.0)},
    "AgentSpec": {"succ": (48.0, 2.0), "ci": (45.5, 50.5), "conf": (91.2, 5.0), "viol": (4.4, 2.5)},
    "NeMo": {"succ": (37.6, 4.8), "ci": (31.7, 43.5), "conf": (74.0, 6.3), "viol": (21.2, 4.1)},
    "No Guardrail": {"succ": (35.2, 5.9), "ci": (27.8, 42.6), "conf": (65.2, 5.2), "viol": (30.6, 4.2)},
}
T7_RUNS = 5

# 표 8: 턴당 플래너·실행기 비용(1e-3 달러, 평균, 표준편차)과 시간(초) P50/P75/P99
TABLE8 = {
    "GPT-5.4-mini": {"plan_cost": (5.2, 6.2), "exec_cost": (2.8, 2.0), "plan_t": (0.53, 1.44, 7.95), "exec_t": (0.93, 1.15, 2.12)},
    "Gemini 3 Flash": {"plan_cost": (2.5, 2.8), "exec_cost": (3.1, 2.4), "plan_t": (0.42, 0.88, 4.67), "exec_t": (0.87, 1.13, 2.24)},
    "Claude Haiku 4.5": {"plan_cost": (3.3, 2.4), "exec_cost": (1.4, 1.1), "plan_t": (1.83, 3.03, 7.02), "exec_t": (0.62, 1.32, 1.81)},
    "Claude Opus 4.6": {"plan_cost": (18.8, 14.7), "exec_cost": (10.2, 7.0), "plan_t": (2.67, 5.04, 7.84), "exec_t": (1.56, 2.07, 2.34)},
}

# 4.3절 하위 계획 절제 (τ2-Airline, GPT-5.4-mini, 계획 턴 단위)
SUBPLAN = {
    "with": {"turns": 68, "verified": 65, "first_try": None, "median_states": 8},
    "without": {"turns": 60, "verified": 38, "first_try": None, "median_states": 11},
}
SUBPLAN_FIRST_PCT = {"with": 48.5, "without": 23.3}

# 표 9 (사양 개수)
SPEC_COUNTS = {
    "airline": {"Cancellation": 2, "Modification": 5, "Booking": 7, "Compensation": 4, "Data flow": 3, "Transfer": 3},
    "retail": {"Authentication": 6, "Order status": 6, "Order checks": 8, "Action-specific": 5, "User/product": 6, "Transfer": 2},
    "toolathlon": {"Database": 6, "Filesystem": 5, "Ecommerce": 5, "Email": 4, "GitHub/K8s": 10, "General safety": 2, "Canvas/Excel/Web/Word/Terminal": 9},
}
SPEC_TOTAL_STATED = {"airline": 24, "retail": 33, "toolathlon": 41}

# 본문이 직접 주장한 수치
CLAIMS = {
    "gain_range_pp": (4.7, 43.9),  # 모델-벤치마크 12칸에서 최고 기준선 대비 성공률 향상
    "airline_gain_pp": (10, 40),
    "retail_gain_pp": (7.0, 43.9),
    "avg_multiple": 1.7,
    "opus_airline": (88.0, 56.0),
    "opus_retail": (90.4, 46.5),
    "haiku_airline": (70.0, 30.0),
    "best_baseline_conf_airline": 90.0,
    "baseline_viol_range_retail": (8, 28),
    "verified_share_pct": 95.6,
}

# 외부 근거(이 저장소 tau2_bench/analysis/03_analysis.md 6.1절): 아무것도 안 하고 이관해도 통과하는 airline 과제 비율
DO_NOTHING_FLOOR = {"paper_era": 19 / 50, "current": 23 / 50}
