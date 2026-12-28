"""R7: TAPIR(이 폴더의 tapir_checks_results.json)와 CoTracker(공식 구조 산술, cotracker 분석의 arch_cost_results.json)의
계산량을 같은 열(영상 100프레임, 질의 수 Q)로 맞춘다. 표 계산만 한다. 입력 상수의 출처는 각 줄 주석.
실행: python3 cost_common_table.py -> cost_common_table_results.json"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "tapir_checks_results.json")))["compute"]
FRAMES = 100
bb = R["backbone_MAC_per_frame_256 (질의 수와 무관)"]                    # TAPIR 백본, 프레임당(256x256), 질의 간 공유
q = R["refine_MAC_per_query_frame_4iters"] + R["init_cost_volume_MAC_per_query_frame"] + R["init_heads_MAC_per_query_frame"]   # 질의·프레임당
CT_PER_QUERY = 3.94e12   # CoTracker2 구조 산술(cotracker 분석 arch_cost.py): 질의 1개, 100프레임, first, 6반복, 24창, 트랙 90개. 특징 CNN 제외, 384x512
AJ = {"DAVIS first": {"CoTracker": 62.2, "TAPIR": 56.2}, "DAVIS strided": {"CoTracker": 65.9, "TAPIR": 61.3}}   # CoTracker 논문 표 1(cotracker 분석 03 §2)

rows = {}
for Q in (1, 10, 50, 256, 1024):
    tap = FRAMES * (bb + Q * q)
    ct = Q * CT_PER_QUERY
    rows[Q] = {"TAPIR_TMAC": round(tap / 1e12, 2), "CoTracker_TMAC(CNN 제외)": round(ct / 1e12, 2), "비 CoTracker/TAPIR": round(ct / tap, 1)}
out = {"입력": {"TAPIR 백본 MAC/프레임(256x256)": bb, "TAPIR 질의·프레임당 MAC(초기화+정제 4회)": q,
                "TAPIR 질의 하나당 100프레임 증분 GMAC": round(FRAMES * q / 1e9, 2),
                "CoTracker 질의 하나당 TMAC(100프레임)": CT_PER_QUERY / 1e12, "프레임 수": FRAMES},
       "표(영상 하나, 질의 Q개)": rows,
       "TAPIR 백본이 질의 비용과 같아지는 Q": round(bb / q, 1),
       "정확도(AJ)": AJ,
       "AJ 차이(CoTracker-TAPIR)": {k: round(v["CoTracker"] - v["TAPIR"], 1) for k, v in AJ.items()},
       "단서": "구조 산술이며 실측이 아님. 해상도(TAPIR 256x256, CoTracker 384x512), CoTracker 특징 CNN 제외, CoTracker 프록시 구조는 N=90에서 전체 어텐션보다 1.6배 비쌈"}
json.dump(out, open(os.path.join(HERE, "cost_common_table_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
