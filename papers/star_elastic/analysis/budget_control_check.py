"""'최대 16% 정확도, 1.9배 지연'의 기준 검산. 그림 1(우)의 표기 값(논문에 인쇄된 숫자)과
부록 표 11, 표 2의 처리량 비를 쓰는 산수. 시뮬레이션이 아니라 닫힌 식 계산이다. 출력: budget_control_results.json

주의: 그림 1(우) 기준선 점수(37.8 등)는 그림 픽셀에서 읽은 값(±1점)이다. 논문 본문에는 곡선의 수치 표가 없다.
"""
import json, math

# 그림 1(우)에 인쇄된 주석 (기준선 = Nano v3 30B 표준 예산 제어, 사고 예산 토큰 수)
ann = [  # (기준선 사고 예산, +정확도(점), 같은 정확도에서 지연 배수, 기준선 점수(그림 판독))
    ("1k", 16.1, 1.8, 37.8), ("4k", 12.3, 1.9, 49.5), ("16k", 9.3, 1.7, 65.0), ("64k", 2.4, 1.5, 76.1)]
out = {"fig1_right_annotations": [
    dict(baseline_budget=b, gain_pts=g, speedup_same_accuracy=s, baseline_score_read=y,
         gain_relative_pct=round(100 * g / y, 1)) for b, g, s, y in ann]}
out["note"] = ("16.1은 점수(%) 차이, 즉 백분율 포인트이며 기준선 1k 예산에서만 나온다. 1.9배는 기준선 4k 정확도와 같아지는 지점에서 읽은 "
               "별개의 동작점이다. 한 동작점에서 둘이 동시에 성립하지 않는다.")

# 시간 모형: 시간 ~ sum(토큰_단계 / 처리량_모델). 처리량은 (a) 표 2의 최대 배치 속도 향상 (b) 활성 파라미터비의 역수
# 토큰 수는 부록 표 11(GPQA, 16k 예산, p.18)의 Avg Reason / Avg Answer (Avg Prompt는 257로 공통)
reason = {"23B-30B": 11020, "12B-12B": 12524, "12B-30B": 12580, "23B-23B": 10812, "30B-12B": 10674, "30B-23B": 10586, "30B-30B": 10518}
answer = {"23B-30B": 1066, "12B-12B": 1291, "12B-30B": 1270, "23B-23B": 1062, "30B-12B": 1106, "30B-23B": 1033, "30B-30B": 1035}
spd_batch = {"30B": 1.0, "23B": 1.8, "12B": 2.4}
act = {"30B": 3.228, "23B": 2.604, "12B": 1.831}   # param_memory_results.json (헤드 포함 활성, B)
spd_active = {k: act["30B"] / v for k, v in act.items()}
def t(setup, spd):
    th, an = setup.split("-")
    return reason[setup] / spd[th[:3]] + answer[setup] / spd[an[:3]]
base_b = t("30B-30B", spd_batch); base_a = t("30B-30B", spd_active)
cost = {}
for s in reason:
    cost[s] = dict(reason_tokens=reason[s], answer_tokens=answer[s],
                   speedup_vs_30_30_using_table2_batch=round(base_b / t(s, spd_batch), 2),
                   speedup_vs_30_30_using_active_params=round(base_a / t(s, spd_active), 2),
                   total_tokens_vs_30_30=round((reason[s] + answer[s]) / (reason["30B-30B"] + answer["30B-30B"]), 3))
out["cost_model_gpqa_16k"] = cost
out["cost_model_assumptions"] = ("디코드만 계산, 프리필과 두 번째 모델의 사고 문맥 재처리(캐시 이식이 지원되지 않음)는 제외. "
    "표 2는 모델마다 최대 배치(36/108/224)에서 잰 처리량이고 지연 측정(NeMo-Skills, 배치 16/30/40)과 다르다.")
out["small_model_thinks_longer"] = {"12B_vs_30B_reason_tokens": round(12524 / 10518, 3), "23B_vs_30B_reason_tokens": round(10812 / 10518, 3)}
out["reason_to_answer_token_ratio_30B"] = round(10518 / 1035, 1)

# 최댓값 편의: 하이브리드 곡선은 (사고 모델, 답 모델, 예산) 후보의 위쪽 포락선. 후보 m개가 같은 참값일 때 최댓값의 기대 초과
def emax(m, steps=20001, lim=8.0):
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    h = 2 * lim / (steps - 1); s = 0.0
    for i in range(steps):
        x = -lim + i * h
        s += x * m * phi(x) * Phi(x) ** (m - 1) * h
    return s
out["expected_max_of_m_standard_normals"] = {m: round(emax(m), 3) for m in (1, 2, 3, 5, 10, 28)}
# 6개 벤치마크 평균 점수의 SE (문항 수 30,198,315,12032,300,300; 두 IFBench는 같은 300문항이라 상관 1로 합산)
N = [30, 198, 315, 12032, 300, 300]
def se_avg(q, corr_ifb=True):
    # 한 모델 점수 평균 SE는 아니고, 두 설정 점수 차의 평균 SE (쌍 불일치율 q)
    v = [q / n for n in N]
    if corr_ifb:
        sd = [math.sqrt(x) for x in v]; var = v[0] + v[1] + v[2] + v[3] + (sd[4] + sd[5]) ** 2
    else:
        var = sum(v)
    return 100 * math.sqrt(var) / 6
out["se_of_avg6_score_difference_pts"] = {f"q={q}": round(se_avg(q), 2) for q in (0.1, 0.2, 0.3, 0.44, 0.92)}
out["se_avg6_note"] = ("q는 문항 수준 불일치율. 0.44는 평균 점수 0.77 두 곡선의 이론 최대(상한), 0.92는 평균 0.38과 0.54의 상한. "
                       "문항 수는 AIME 30, GPQA 198, LCB 315(역산), MMLU-Pro 12032(가정), IFBench 300 두 번.")
# 동작점별: 점수차 / SE
for b, g, s, y in ann:
    p1, p2 = y / 100, (y + g) / 100
    q_up = min(p1 + p2, 2 - p1 - p2)
    out.setdefault("gain_over_se_upper", {})[b] = dict(gain=g, se_upper=round(se_avg(q_up), 2), ratio=round(g / se_avg(q_up), 2),
                                                          se_q02=round(se_avg(0.2), 2), ratio_q02=round(g / se_avg(0.2), 2))
json.dump(out, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), "budget_control_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
