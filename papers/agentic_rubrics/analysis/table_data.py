"""논문(ACL 2026, 15265-15290쪽)에 인쇄된 표·본문 수치의 전사. 모든 값은 원문 위치를 주석으로 적었다."""

N_TASKS = 500          # SWE-Bench Verified 500문항 (3.2절)
K = 16                 # 과제당 롤아웃 수 (3.2절)

# 그림 2 왼쪽 표: Best@16 해결률(%)  [Qwen3-32B, Qwen3-Coder-30B-A3B]
FIG2 = {
    "Oracle Pass@16":           (51.4, 65.6),
    "Random Pass@16":           (22.6, 39.6),   # 무작위 선택 = 롤아웃 평균 해결률
    "Self-Consistency":         (33.2, 47.6),
    "Patch Classifier":         (37.1, 50.2),
    "Agentic Tests":            (33.6, 49.0),
    "Agentic Patch Similarity": (35.0, 49.6),
    "Agentic Rubrics":          (40.6, 54.2),
}
BASELINES = ["Self-Consistency", "Patch Classifier", "Agentic Tests", "Agentic Patch Similarity"]

# 표 4 (부록 A.3): 같은 Sonnet-4.5 기반 에이전트 검증기의 비용(USD)과 Qwen3-32B Best@16
TABLE4 = {  # 이름: (artifact_cost, grading_cost_per_rollout, api_calls, best16_q32b)
    "Patch Sim.": (0.640, 0.006, 48.5, 36.6),
    "Tests":      (0.499, 0.001, 29.2, 33.6),
    "Rubrics":    (0.245, 0.003, 22.9, 40.6),
}
TABLE4_TOTAL_TEXT = {"Patch Sim.": 0.736, "Tests": 0.515, "Rubrics": 0.293}  # A.3 본문의 Best@16 총비용

# 표 2 (5.3절): 판정 모델별 Best@16 (평균 ± 값). 캡션은 Qwen3-Coder 롤아웃, 본문은 "Qwen3-32B 롤아웃"
TABLE2 = {"GPT-5-mini": (52.6, 2.20), "GPT-5 low": (54.2, 2.22), "GPT-5 medium": (54.3, 2.25), "GPT-5 high": (55.0, 2.21)}

# 5.2절: 저장소 접근 없이 같은 Sonnet-4.5로 만든 비에이전트 루브릭의 하락(%p)
NONAGENTIC_DROP = {"Qwen3-32B": 4.0, "Qwen3-Coder": 1.4}

# 표 3 (A.1): 사람이 쓴 정답 패치에 대한 루브릭 평균 가중 점수
TABLE3 = {"Opus-4.5": 0.8658, "GPT-5": 0.8413, "Sonnet-4.5": 0.8233, "Gemini-3-Pro": 0.8082,
          "Meta-CWM": 0.8015, "Qwen3-Coder-30B-A3B": 0.8037, "Qwen3-32B": 0.6729}

# 그림 9 / A.2: 루브릭 파일 파싱 성공률(%) (그림 값)
PARSE_OK = {"Opus-4.5": 97.6, "Sonnet-4.5": 99.4, "Gemini-3-Pro": 96.8, "GPT-5": 86.2,
            "Qwen3-Coder-30B-A3B": 88.2, "Qwen3-32B": 74.6, "Meta-CWM": 69.4}
PARSE_OK_TEXT_SONNET = 97.8   # A.2 본문의 값

# A.4 판정 불안정(flaky) 연구: 모델당 20과제 x 5항목 = 100항목, 항목당 5회 판정
FLAKY = {"Sonnet-4.5": (2, 100), "Qwen3-32B": (9, 100)}

# 4.2.1: 루브릭 점수와 GT 테스트 통과의 정렬 (Qwen3-32B 롤아웃, Sonnet-4.5 루브릭)
ROC_AUC, PR_AUC = 0.886, 0.722
ACCEPT_THRESHOLD = 0.7   # 4.2.2의 수용 문턱

# 4.2.2 그림 5: 100개 과제 부분집합의 효용 라벨(GPT-5 medium, 정답 패치·테스트를 기준으로 줌)
FIG5A = {"High": 78.0, "Low": 22.0, "Core Semantics": 45.0, "API/Compat": 12.8, "Structure/Scope": 10.1,
         "Edge Coverage": 8.2, "Other(Valid)": 1.7, "Low-Signal": 12.1, "Over-Specified": 4.0, "Spec Conflict": 3.8,
         "Test Mismatch": 1.8, "Other(Spurious)": 0.4}
FIG5B = {"High": 54.0, "Low": 46.0, "Root Cause Missed": 17.5, "Missing Edges": 15.1, "API Break": 6.1, "Rule Break": 5.6,
         "Wrong Layer": 3.1, "Scope Creep": 2.6, "Other(Valid)": 2.5, "Band-Aid Fix": 2.0,
         "Over-Specified Fix": 8.7, "Redundant Signal": 8.5, "Test Rules Mismatch": 8.2, "Ref Patch Conflict": 6.8,
         "Eval Bug": 5.8, "Spec Clash": 5.7, "Irrelevant Rule": 1.8, "Other(Spurious)": 0.1}

# 그림 6a / 5.1절 본문: 루브릭 에이전트별 Best@16 (Qwen3-Coder 롤아웃). 본문 서술값. 그림 읽음값은 별도.
FIG6A_TEXT = {"Opus-4.5/Sonnet-4.5/Gemini-3-Pro": 54, "Qwen3-Coder/CWM": 45, "Qwen3-32B": 43}
# 그림 6a의 K=16 점을 눈으로 읽은 근사값(+-1%p): Qwen3-Coder 롤아웃
FIG6A_READ = {"Opus 4.5": 56, "Sonnet 4.5": 55.5, "Gemini 3 Pro": 54, "GPT-5": 50, "CWM": 47.8, "Qwen Coder": 46.2, "Qwen3-32B": 45}
# 그림 7: Qwen3-32B 롤아웃, Qwen3-32B 검증기(기본 / SFT)의 K=16 눈 읽음 근사값(+-1%p)
FIG7_READ = {"Agentic Rubrics SFT": 35.5, "Agentic Rubrics Base": 30.8, "Patch Classifier SFT": 27.5, "Patch Classifier Base": 24.8}
