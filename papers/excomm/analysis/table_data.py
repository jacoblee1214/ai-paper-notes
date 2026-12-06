"""ExComm(arXiv:2605.22102v1) 논문에 인쇄된 표의 전사값. 출처는 각 변수의 주석.

모든 값은 paper/paper.txt(pdftotext -layout)에서 옮겼고 단위는 %입니다.
열 순서는 [AIME 2024, AIME 2025, GAIA L1, GAIA L2, GAIA L3, Avg]입니다.
"""

BENCH = ["AIME24", "AIME25", "GAIA-L1", "GAIA-L2", "GAIA-L3"]
# 과제 수: AIME는 각 30문항(HF 데이터셋). GAIA는 공식 코드의 benchmarks/gaia_task_ids.json이 L1 50, L2 50, L3 27개를 고정
# (논문 표 2 설명은 "GAIA L1/L2는 50개 부분집합"). 모두 3회 반복의 평균(논문 4.1절).
N_TASKS = [30, 30, 50, 50, 27]
N_RUNS = 3

# 표 2: 메인 결과 (다수결 정확도, N=4, 3회 평균)
TABLE2 = {
    "Gemini-2.5-Flash-Lite": {
        "Base Agent":          [61.4, 46.1, 35.8, 21.5, 5.9, 34.1],
        "Sequential Revision": [60.3, 46.9, 35.2, 21.8, 4.9, 33.8],
        "Independent":         [65.3, 52.2, 44.0, 28.5, 9.0, 39.8],
        "Independent + SR":    [65.3, 54.2, 42.7, 29.2, 5.6, 39.4],
        "Tree Search":         [67.2, 53.9, 41.0, 30.0, 10.2, 40.5],
        "ExComm":              [72.5, 60.6, 52.2, 30.8, 14.8, 46.2],
    },
    "Qwen3.5-4B": {
        "Base Agent":          [76.9, 60.0, 53.7, 38.8, 16.4, 49.2],
        "Sequential Revision": [78.6, 60.6, 54.0, 36.7, 21.0, 50.2],
        "Independent":         [84.2, 70.6, 61.7, 46.8, 20.1, 56.7],
        "Independent + SR":    [83.3, 72.2, 60.8, 43.7, 26.5, 57.3],
        "Tree Search":         [78.3, 62.8, 58.7, 45.3, 16.7, 52.4],
        "ExComm":              [87.8, 75.8, 69.5, 49.8, 28.7, 62.3],
    },
}
PARALLEL = ["Independent", "Independent + SR", "Tree Search", "ExComm"]

# 표 3: 오류 회복률(%), 비평 모델 3개 평균
TABLE3 = {
    "Gemini-2.5-Flash-Lite": {
        "Independent":      [32.6, 20.5, 16.6, 12.9, 9.7, 18.5],
        "Independent + SR": [28.7, 25.2, 18.6, 12.8, 14.4, 19.9],
        "Tree Search":      [22.5, 10.8, 12.3, 10.6, 8.4, 12.9],
        "ExComm":           [50.6, 43.9, 42.7, 30.7, 25.6, 38.7],
    },
    "Qwen3.5-4B": {
        "Independent":      [67.1, 59.6, 43.3, 38.5, 30.7, 47.8],
        "Independent + SR": [69.8, 71.2, 55.5, 46.2, 45.7, 57.7],
        "Tree Search":      [66.6, 59.3, 44.6, 48.9, 37.5, 51.4],
        "ExComm":           [70.7, 76.3, 61.7, 53.7, 46.5, 61.8],
    },
}

# 표 4: 규모 확장
TABLE4A = {  # Qwen3-235B-A22B-Instruct, N=4
    "Base Agent":          [80.6, 69.7, 53.7, 39.7, 21.0, 52.9],
    "Seq. Revision":       [80.8, 69.2, 53.2, 39.3, 23.8, 53.3],
    "Independent":         [89.2, 76.4, 60.8, 46.5, 22.8, 59.1],
    "Independent + SR":    [88.9, 74.2, 59.3, 45.0, 29.9, 59.5],
    "Tree Search":         [86.1, 75.0, 57.7, 45.7, 25.3, 58.0],
    "ExComm":              [89.7, 83.1, 62.7, 50.2, 29.3, 63.0],
}
TABLE4B = {  # Gemini-2.5-Flash-Lite, N=8
    "Independent":      [71.5, 60.4, 46.7, 32.7, 12.5, 44.7],
    "Independent + SR": [69.4, 61.5, 48.1, 32.2, 9.6, 44.2],
    "Tree Search":      [67.8, 53.9, 48.6, 30.9, 9.3, 42.1],
    "ExComm":           [74.6, 64.0, 59.3, 40.8, 14.0, 50.5],
}

# 표 5: 통신 기준선(Gemini, N=4)
TABLE5_ACC = {
    "Multi-Agent Debate": [64.4, 52.8, 49.3, 30.0, 8.3, 41.0],
    "Mixture-of-Agents":  [63.9, 52.5, 51.3, 34.0, 11.1, 42.6],
    "ExComm":             [72.5, 60.6, 52.2, 30.8, 14.8, 46.2],
}
TABLE5_DIV_TRAJ = {
    "Multi-Agent Debate": [53.3, 54.7, 51.1, 51.5, 54.2, 53.0],
    "Mixture-of-Agents":  [2.8, 2.5, 5.4, 5.7, 4.5, 4.2],
    "ExComm":             [63.1, 62.1, 59.7, 58.7, 59.1, 60.5],
}
TABLE5_DIV_STEP = {
    "Multi-Agent Debate": [46.2, 45.4, 42.3, 42.3, 44.8, 44.2],
    "Mixture-of-Agents":  [10.9, 11.3, 13.3, 13.3, 11.8, 12.1],
    "ExComm":             [55.4, 52.6, 51.0, 48.2, 49.1, 51.3],
}

# 표 6: 구성 요소 절제(Gemini, AIME 2024 / GAIA L3), 누적 방식
TABLE6 = {
    "acc": {"Independent": (65.3, 9.0), "+ Consistency Module": (68.3, 8.0),
            "+ Soft Belief Updates": (71.4, 9.3), "+ Diversification Module": (72.5, 14.8)},
    "rec": {"Independent": (32.6, 9.7), "+ Consistency Module": (33.5, 12.0),
            "+ Soft Belief Updates": (33.6, 13.3), "+ Diversification Module": (50.6, 25.6)},
}

# 표 7: 지연(Gemini, 분) 과 정확도 평균(AIME 평균, GAIA 평균)
TABLE7 = {
    "Independent (N=8)":      (8, 7.94, 66.0, 30.6),
    "Independent + SR (N=8)": (8, 9.57, 65.5, 30.0),
    "Tree Search (N=8)":      (8, 7.38, 60.8, 29.6),
    "ExComm (N=4)":           (4, 10.45, 66.5, 32.6),
}

# 표 1: 오류 유형(AIME, GAIA), Gemini 4개 병렬 에이전트, 비평 모델 3개 평균
TABLE1 = {"Common": (5.6, 13.6), "Neutral": (22.9, 19.4), "Conflicting": (71.5, 67.0)}

# 그림 2에서 눈으로 읽은 값(근사, 비용 +-0.1, 정확도는 표 2, 4(b)와 일치): AIME 2024, Gemini, 정규화 API 비용
FIG2 = {
    "Independent":      {4: (1.00, 65.3), 8: (1.75, 71.5)},
    "Independent + SR": {4: (1.30, 65.3), 8: (2.45, 69.4)},
    "Tree Search":      {4: (1.15, 67.2), 8: (2.05, 67.8)},
    "ExComm":           {4: (1.35, 72.5), 8: (2.85, 74.6)},
}
