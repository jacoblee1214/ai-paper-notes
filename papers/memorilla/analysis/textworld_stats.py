"""TextWorld 결과(논문 6절, 그림 8, 부록 G)의 표본 크기와 검정력 점검.

논문이 보고한 값: avg@3 ICL 0.186, 학습 안 한 메모리 0.153, Memorilla 0.242. pass@3 0.250, 0.225, 0.375. 평가 40 프롬프트
(서로 다른 게임 30개, medium과 hard 5개씩이 프롬프트 변형으로 두 번), 프롬프트당 3 롤아웃. 종료 비율 ICL 71% 대 58%가 4,096
토큰 예산을 다 쓴 롤아웃 비율.
롤아웃 단위 자료는 공개되지 않아 요약 수치만으로 가능한 검정을 한다. 결과는 textworld_stats_results.json.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("textworld_stats_results.json")
N_PROMPT, K = 40, 3
EPIS = N_PROMPT * K


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    res = {}
    # 1. pass@3: 40개 프롬프트에서 10 대 15 (또는 9)
    k_icl, k_mem, k_untr = 10, 15, 9
    res["pass3_counts"] = {"ICL": k_icl, "untrained": k_untr, "Memorilla": k_mem, "n": N_PROMPT}
    res["pass3_wilson"] = {"ICL": wilson(k_icl, 40), "Memorilla": wilson(k_mem, 40), "untrained": wilson(k_untr, 40)}
    res["pass3_fisher_unpaired_p"] = float(stats.fisher_exact([[k_mem, 40 - k_mem], [k_icl, 40 - k_icl]])[1])
    # 쌍체 최선 시나리오: 불일치 프롬프트가 net 5개 차이일 때 부호 검정 p
    sign = {}
    for wins, losses in ((5, 0), (6, 1), (7, 2), (8, 3), (10, 5)):
        sign[f"{wins}-{losses}"] = float(stats.binomtest(wins, wins + losses, 0.5).pvalue)
    res["pass3_paired_sign_test_p_if_net_5"] = sign
    res["pass3_note"] = "순차이는 15-10=5 프롬프트. 쌍체로 5-0이어야 p=0.0625이고, 5개가 모두 한 방향이어도 양측 0.05를 넘는다"
    # 2. avg@3: 120 롤아웃. 군집(프롬프트당 3개)을 설계 효과로 반영
    p_icl, p_mem, p_untr = 0.186, 0.242, 0.153
    res["avg3_wilson_naive_n120"] = {"ICL": wilson(round(p_icl * EPIS), EPIS), "Memorilla": wilson(round(p_mem * EPIS), EPIS)}
    out = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        deff = 1 + (K - 1) * rho
        se = math.sqrt((p_icl * (1 - p_icl) + p_mem * (1 - p_mem)) / EPIS * deff)
        z = (p_mem - p_icl) / se
        out[f"icc={rho}"] = {"deff": round(deff, 2), "se": round(se, 4), "z": round(z, 2), "p_two_sided": round(2 * (1 - stats.norm.cdf(abs(z))), 3)}
    res["avg3_diff_z_by_icc"] = out
    res["avg3_diff"] = round(p_mem - p_icl, 3)
    res["avg3_note"] = "한 프롬프트의 3롤아웃은 같은 게임이라 상관이 크다(ICC가 0.5 이상일 가능성이 높음). medium과 hard의 5+5 게임은 프롬프트 변형으로 두 번 들어가 독립 단위는 30게임에 가깝다"
    # 3. 필요한 표본: 0.186 -> 0.242 차이를 80% 검정력으로 보려면 (독립 롤아웃 가정)
    h = 2 * math.asin(math.sqrt(p_mem)) - 2 * math.asin(math.sqrt(p_icl))
    n_per_arm = 2 * ((1.96 + 0.84) / h) ** 2
    res["needed_independent_episodes_per_arm_80pct_power"] = int(math.ceil(n_per_arm))
    res["needed_games_if_icc_0.6_k3"] = int(math.ceil(n_per_arm * (1 + 2 * 0.6) / 3))
    # 4. "ICL이 4,096 토큰 예산을 소진한 롤아웃 71% 대 58%"
    a, b = 0.71, 0.58
    for rho in (0.0, 0.6):
        deff = 1 + (K - 1) * rho
        se = math.sqrt((a * (1 - a) + b * (1 - b)) / EPIS * deff)
        z = (a - b) / se
        res[f"budget_exhaust_71_vs_58_icc{rho}"] = {"z": round(z, 2), "p": round(2 * (1 - stats.norm.cdf(abs(z))), 3)}
    # 5. 3 시드 평균 가능성: avg@3 0.186=67/360, 0.153=55/360, 0.242=87/360
    res["granularity_check"] = {
        "k/120_candidates": {"0.186": [round(i / 120, 4) for i in (22, 23)], "0.242": round(29 / 120, 4), "0.153": [round(i / 120, 4) for i in (18, 19)]},
        "k/360": {"0.186": round(67 / 360, 4), "0.153": round(55 / 360, 4), "0.242": round(87 / 360, 4)},
        "reading": "0.186과 0.153은 k/120(3롤아웃x40)이 아니라 k/360에는 반올림하여 맞는다. 저장소 rl/README가 기준선을 시드 3개(0,1,2)로 평가해 평균하라고 한 것과 합치한다. Memorilla 0.242는 29/120과 87/360 어느 쪽도 가능. 논문 본문은 이 비대칭을 적지 않음"}
    # 6. 시뮬레이션: 진짜 격차 0, 프롬프트 난이도 이질성이 있을 때 pass@3 격차 >=5 프롬프트가 나올 확률
    rng = np.random.default_rng(0)
    trials, hits = 20000, 0
    for _ in range(trials):
        # 프롬프트별 성공 확률 ~ Beta(0.5,1.5) (평균 0.25, 이질적). 두 방법이 같은 분포
        pa = rng.beta(0.5, 1.5, N_PROMPT)
        pb = rng.beta(0.5, 1.5, N_PROMPT)
        ea = (rng.random((N_PROMPT, K)) < pa[:, None]).any(axis=1).sum()
        eb = (rng.random((N_PROMPT, K)) < pb[:, None]).any(axis=1).sum()
        hits += (eb - ea) >= 5
    res["null_sim_P_pass3_gap_ge_5_prompts"] = {"trials": trials, "prob": round(hits / trials, 3),
                                                "setup": "두 방법의 프롬프트별 성공확률을 독립으로 Beta(0.5,1.5)에서 뽑는 극단적 귀무(방법 효과 0이지만 프롬프트x방법 상호작용 큼)"}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
