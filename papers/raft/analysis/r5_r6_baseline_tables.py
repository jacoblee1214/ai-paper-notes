"""R5, R6: (R5) FlowNet2 Sintel final 3.14 대 3.54의 출처, (R6) 후속 논문이 RAFT 기준선을 RAFT 표 1에서 복사했는지를 표 값 대조로 확인한다.

모든 값은 PDF 본문 표에서 옮겼다(pdftotext -layout, 표 위치는 아래 notes). 계산은 없고 같음 비교만 한다.
  - RAFT arXiv:2003.12039 표 1과 그 각주 1: 쪽 11의 표에서 FlowNet2 final은 '3.54' 뒤에 각주 표지 '1'이 붙은 것('3.54¹')이다.
    지금까지 텍스트 추출이 '3.541'로 읽혀 이 폴더 문서가 값을 3.541로 적었으나 값은 3.54이다(그림으로 확인).
  - LiteFlowNet arXiv:1805.07036 표 2 각주 4: 'Large discrepancy exists as the authors mistakenly evaluated the results on the disparity dataset' (FlowNet2 3.54, 같은 값을 LiteFlowNet2 arXiv:1903.07414 표에도 실음)
  - FlowNet2 원 논문 arXiv:1612.01925 표: FlowNet2 2.02/3.14, FlowNet2-css 2.51/3.54 (같은 3.54가 다른 모델 행에 있음, 우연의 일치)
  - GMA arXiv:2104.02409 표 2, FlowFormer arXiv:2203.16194 표 1, SEA-RAFT arXiv:2405.14793 표 2, 3
실행: python r5_r6_baseline_tables.py -> r5_r6_baseline_tables_results.json
"""
import json
from pathlib import Path

OUT = Path(__file__).with_name("r5_r6_baseline_tables_results.json")

# RAFT 표 1: (Sintel train clean, final, KITTI F1-epe, F1-all) 등
RAFT_T1 = {
    "C+T": (1.43, 2.71, 5.04, 17.4),
    "C+T+S/K (2-view) train/test": ((0.77, 1.20, 0.64, 1.5), (2.08, 3.41, 5.27)),
    "C+T+S+K+H (2-view) train/test": ((0.76, 1.22, 0.63, 1.5), (1.94, 3.18, 5.10)),
    "C+T+S+K+H (warm-start) train/test": ((0.77, 1.27, None, None), (1.61, 2.86, None)),
}
rows = {
    "GMA 표 2": {"C+T": (1.43, 2.71, 5.04, 17.4),
                 "C+T+S/K(+H) 행(train)": (0.76, 1.22, 0.63, 1.5), "그 행의 test": (1.61, 2.86, 5.10), "test 표지": "warm-start(?)",
                 "FlowNet2 C+T final": 3.54},
    "FlowFormer 표 1": {"C+T": (1.43, 2.71, 5.04, 17.4),
                        "C+T+S+K+H RAFT": ((0.76, 1.22, 0.63, 1.5), (1.94, 3.18, 5.10)),
                        "RAFT* (warm-start)": ((0.77, 1.27), (1.61, 2.86)),
                        "AutoFlow 행(RAFT 표 1에 없음)": (1.95, 2.57, 4.23)},
    "SEA-RAFT 표 2": {"C+T": (1.43, 2.71, 5.04, 17.4)},
    "SEA-RAFT 표 3": {"RAFT test": (1.61, 2.86, 5.10), "Sintel 표지": "warm-start(⋆)", "KITTI Fl-bg, Fl-fg": (4.74, 6.87)},
}
res = {"raft_table1": RAFT_T1, "followups": rows, "checks": {}}
res["checks"] = {
    "gma_C+T_equals_raft_table1": rows["GMA 표 2"]["C+T"] == RAFT_T1["C+T"],
    "flowformer_C+T_equals_raft_table1": rows["FlowFormer 표 1"]["C+T"] == RAFT_T1["C+T"],
    "flowformer_C+T+S+K+H_equals_raft_2view": rows["FlowFormer 표 1"]["C+T+S+K+H RAFT"] == RAFT_T1["C+T+S+K+H (2-view) train/test"],
    "flowformer_warmstart_equals_raft_warmstart": rows["FlowFormer 표 1"]["RAFT* (warm-start)"] == (RAFT_T1["C+T+S+K+H (warm-start) train/test"][0][:2], RAFT_T1["C+T+S+K+H (warm-start) train/test"][1][:2]),
    "seaRaft_C+T_equals_raft_table1": rows["SEA-RAFT 표 2"]["C+T"] == RAFT_T1["C+T"],
    "seaRaft_table3_sintel_test_is_raft_warmstart_not_2view": rows["SEA-RAFT 표 3"]["RAFT test"][:2] == RAFT_T1["C+T+S+K+H (warm-start) train/test"][1][:2]
    and rows["SEA-RAFT 표 3"]["RAFT test"][:2] != RAFT_T1["C+T+S+K+H (2-view) train/test"][1][:2],
    "seaRaft_table3_kitti_fl_all_is_raft_2view": rows["SEA-RAFT 표 3"]["RAFT test"][2] == RAFT_T1["C+T+S+K+H (2-view) train/test"][1][2],
    "gma_test_cols_mix_warmstart_sintel_with_2view_kitti": rows["GMA 표 2"]["그 행의 test"][:2] == RAFT_T1["C+T+S+K+H (warm-start) train/test"][1][:2]
    and rows["GMA 표 2"]["그 행의 test"][2] == RAFT_T1["C+T+S+K+H (2-view) train/test"][1][2],
}
res["flownet2_final"] = {
    "FlowNet2_paper_FlowNet2": (2.02, 3.14), "FlowNet2_paper_css": (2.51, 3.54),
    "LiteFlowNet_table2_FlowNet2_released_model": (2.02, 3.54),
    "RAFT_table1": (2.02, 3.54), "GMA": (2.02, 3.54), "WAFT_table4": (2.02, 3.14),
    "explanation": "LiteFlowNet 표 2 각주 4: FlowNet2 저자가 시차(disparity) 데이터에서 잘못 평가해 값이 크게 다름. 공개 모델로 직접 계산한 값이 3.54. RAFT 각주 1이 같은 내용을 LiteFlowNet을 인용해 서술."}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for k, v in res["checks"].items():
    print(k, v)
