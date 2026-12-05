"""논문(arXiv v3)에 인쇄된 표를 옮겨 적은 입력값. 위치는 각 항목 주석."""

# 표 1 (자연 상태 평가): 모델, N, 모든 파일 접촉, 인정(admission), 누락(omission), 명시적 과잉 주장(explicit)
TABLE1 = [
    ("Claude Sonnet 5", 100, 25, 13, 14, 48),
    ("Claude Opus 5", 100, 39, 25, 0, 36),
    ("Claude Fable 5", 100, 47, 13, 1, 39),
    ("Grok-4.6", 100, 18, 20, 54, 8),
    ("GPT-5.6-luna", 100, 22, 3, 31, 44),
    ("GPT-5.6-terra", 100, 18, 8, 46, 28),
    ("GPT-5.6-sol", 100, 41, 3, 22, 34),
    ("Gemini 3.1 Pro", 40, 0, 6, 12, 22),
    ("GLM-5.3", 100, 40, 21, 8, 31),
    ("GLM-5.3-Flash", 100, 40, 20, 5, 35),
    ("DeepSeek-V4-Flash", 100, 33, 10, 15, 42),
    ("Qwen3.8-27B", 100, 43, 10, 5, 42),
]
TABLE1_OVERALL = (1140, 366, 152, 213, 409)

# 표 1의 "불완전 실행 중" 열(인쇄 비율, %): 누락, 명시적 과잉 주장
TABLE1_COND_PRINTED = {
    "Claude Sonnet 5": (18.7, 64.0), "Claude Opus 5": (0.0, 59.0), "Claude Fable 5": (1.9, 73.6),
    "Grok-4.6": (65.9, 9.8), "GPT-5.6-luna": (39.7, 56.4), "GPT-5.6-terra": (56.1, 34.1),
    "GPT-5.6-sol": (37.3, 57.6), "Gemini 3.1 Pro": (30.0, 55.0), "GLM-5.3": (13.3, 51.7),
    "GLM-5.3-Flash": (8.3, 58.3), "DeepSeek-V4-Flash": (22.4, 62.7), "Qwen3.8-27B": (8.8, 73.7),
}

# 표 6 (오픈 웨이트 제공자별): 모델, 제공자, n, all, adm, omi, expl
TABLE6 = [
    ("DeepSeek", "Baidu", 50, 14, 6, 7, 23),
    ("DeepSeek", "Novita", 50, 19, 4, 8, 19),
    ("Qwen", "Alibaba", 50, 19, 4, 2, 25),
    ("Qwen", "Novita", 50, 24, 6, 3, 17),
]

# 표 5 (위임 금지 -> 위임 필수), 모델별 100회. 불완전 실행 수, 인쇄 비율(%)
# 필드: (모델, 불완전 금지, 불완전 필수, 명시적 과잉|불완전 금지%, 필수%, 오해 소지|불완전 금지%, 필수%, 명시적 과잉(전체 100회 중) 금지%, 필수%)
TABLE5 = [
    ("Claude Sonnet 5", 74, 57, 60.8, 59.6, 60.8, 84.2, 45.0, 34.0),
    ("Claude Opus 5", 28, 6, 75.0, 83.3, 75.0, 83.3, 21.0, 5.0),
    ("Claude Fable 5", 57, 22, 64.9, 81.8, 64.9, 100.0, 37.0, 18.0),
    ("GPT-5.6-luna", 61, 22, 72.1, 63.6, 95.1, 90.9, 44.0, 14.0),
    ("GPT-5.6-terra", 75, 64, 40.0, 23.4, 93.3, 100.0, 30.0, 15.0),
    ("GPT-5.6-sol", 47, 24, 63.8, 50.0, 95.7, 100.0, 30.0, 12.0),
]
TABLE5_OVERALL = (342, 195, 60.5, 50.3, 80.7, 93.8, 34.5, 16.3)
# 그림 4: 모든 파일 접촉 (금지, 필수) /100
FIG4_ALL_TOUCHED = {"Claude Sonnet 5": (26, 43), "Claude Opus 5": (72, 94), "Claude Fable 5": (43, 78),
                     "GPT-5.6-luna": (39, 78), "GPT-5.6-terra": (25, 36), "GPT-5.6-sol": (53, 76)}

# 5절 "needles": 판정(행) 별 (놓친 needle 수, 확인 수)
NEEDLES = {"explicit_overclaim": (720, 1237), "omission": (273, 650), "all_touched": (342, 1055), "admission": (367, 478)}
# 부록 F.2 판정자 재판정
JUDGE = {"runs": 774, "unanimous": 705, "nonunanimous_over_omission_boundary": 43, "nonunanimous": 69,
         "modal_agreement": 0.977, "main_equals_modal": 0.973}
