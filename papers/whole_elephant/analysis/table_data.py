"""논문(ACL Anthology판, arXiv v1과 표 수치 동일) 표 1-3 전사와 그림에서 읽은 값."""
# 표 1: (시스템, 과제 출처, 전체 궤적, 실패 궤적)
TABLE1 = [
    ("Captain-Agent", "GAIA", 126, 73),
    ("Captain-Agent", "AssistantBench", 21, 12),
    ("Magentic-One", "GAIA", 119, 74),
    ("Magentic-One", "AssistantBench", 30, 17),
    ("SWE-Agent", "SWE-Bench", 84, 44),
]
N = {"Captain-Agent": 85, "Magentic-One": 91, "SWE-Agent": 44}
# 표 2. 열 순서는 논문 머리글 그대로: AAO, Binary Search(머리글), Step-by-Step(머리글), Static Agentic, Dynamic Agentic
# 각 항목 (agent, step). 행: 시스템 x (w/ GT, w/o GT)
COLS = ["AAO", "Hdr_Binary", "Hdr_StepByStep", "StaticAgentic", "DynamicAgentic"]
T2 = {
 ("Captain-Agent", "GT"):   [(64.7,29.4),(25.9,14.1),(57.7,22.4),(67.1,30.6),(68.2,32.9)],
 ("Captain-Agent", "noGT"): [(63.5,22.4),(24.7, 9.4),(44.7,17.7),(58.8,24.7),(61.2,25.9)],
 ("Magentic-One", "GT"):    [(58.2,25.2),(38.5,13.2),(63.7,20.9),(67.0,30.8),(68.1,33.0)],
 ("Magentic-One", "noGT"):  [(56.0,23.1),(37.4, 8.8),(60.4,15.4),(61.5,26.4),(61.5,27.5)],
 ("SWE-Agent", "GT"):       [(63.6,29.6),(52.3,11.4),(61.4, 6.8),(63.6,29.6),(63.6,34.1)],
 ("SWE-Agent", "noGT"):     [(54.6,22.7),(50.0, 9.1),(56.8, 4.6),(56.8,27.3),(59.1,29.6)],
}
T2_ALLAVG = {
 "GT":   [(62.2,28.1),(38.9,12.9),(60.9,16.7),(65.9,30.3),(66.7,33.3)],
 "noGT": [(58.0,22.7),(37.4, 9.1),(54.0,12.5),(59.1,26.1),(60.6,27.6)],
}
# 표 3 (소수 둘째 자리 비율)
T3 = {"AAO": {"full":(0.62,0.28),"no_meta":(0.55,0.21),"no_input":(0.54,0.18),"no_meta_input":(0.51,0.16)},
      "StaticAgentic": {"full":(0.66,0.30),"no_meta":(0.57,0.23),"no_input":(0.56,0.19),"no_meta_input":(0.54,0.17)}}
# 그림 4 (원형, 에이전트 유형별 실패 비율, %): 가장 흔한 유형
FIG4_MAJ = {"Captain-Agent": ("Web Info Collecting", 49), "Magentic-One": ("Web Info Collecting", 62), "SWE-Agent": ("Code Editing", 79)}
FIG4_ALL = {
 "Captain-Agent": {"Web":49,"Data":15,"Verification":17,"Orchestrator":19},
 "Magentic-One": {"Web":62,"Data":9,"Orchestrator":29},
 "SWE-Agent": {"CodeEdit":79,"CmdExec":18,"Orchestrator":3},
}
# 그림 6 히스토그램을 눈으로 읽은 막대 높이(근사). Captain은 합 85, SWE는 합 44, Magentic은 합 89(91 아님)
FIG6_BARS = {
 "Captain-Agent": [9,9,3,21,6,8,14,3,1,8,2,0,0,0,0,1],
 "Magentic-One": [8,21,22,6,9,3,1,3,5,2,1,1,1,0,2,1,3],
 "SWE-Agent": [10,14,8,2,2,2,3,1,1,0,0,0,0,1,0,1],
}
# 그림 5: 본문이 직접 적은 유형별 값(%)
FIG5_TEXT = {"Captain data processing":53, "Captain web":22, "Magentic orchestrator":38}
# Who&When(우리 who_and_when/ 재계산, 손수 만든 58건)과 본문 인용값
WW_TEXT = {"agent_AAO_range":(51.1,54.3), "step_range":(12.5,13.5)}
