"""R1: 표 9의 VideoCoCa-g, VideoPrism-g MSR-VTT 값이 어느 분할의 값인지 원 논문 표로 대조한다(PDF 읽기, 값은 손으로 옮김).
VideoPrism(arXiv:2402.13217) 표 3 = MSRVTT 1K-A(1,000개), 표 18 = MSRVTT full(2,990개). VideoCoCa(arXiv:2212.04979) 부록 표 (a) = MSR-VTT Full(사용 가능한 시험 부분집합).
InternVideo2의 MSR-VTT 평가는 공식 설정 이름(`msrvtt_1k_test_match`)으로 1K-A로 보이고 논문은 분할을 적지 않는다.
결과: retrieval_protocol_results.json
"""
import json
from pathlib import Path

T9 = {"VideoCoCa-g": (34.4, 64.7), "VideoPrism-g": (39.7, 71.0), "InternVideo2-1B": (51.9, 50.9), "InternVideo2-6B": (55.9, 53.7)}
VP_T18_FULL = {"VideoCoCa-g": (34.3, 64.7), "VideoPrism-g": (39.7, 71.0)}   # VideoPrism 표 18, 2,990개
VP_T3_1KA = {"VideoCoCa-g": (43.9, 45.4), "VideoPrism-g": (52.7, 51.7)}      # VideoPrism 표 3, 1K-A
VCOCA_FULL = {"VideoCoCa-g": (34.3, 64.7)}                                     # VideoCoCa 자체 보고
res = {"table9_as_printed": T9, "videoprism_table18_full_split": VP_T18_FULL, "videoprism_table3_1KA": VP_T3_1KA, "videococa_own_full": VCOCA_FULL}
res["table9_rows_match_full_split"] = {k: {"T2V_diff": round(T9[k][0] - VP_T18_FULL[k][0], 2), "V2T_diff": round(T9[k][1] - VP_T18_FULL[k][1], 2)} for k in VP_T18_FULL}
res["asymmetry_V2T_minus_T2V"] = {"table9_VideoCoCa": round(T9["VideoCoCa-g"][1] - T9["VideoCoCa-g"][0], 1), "table9_VideoPrism": round(T9["VideoPrism-g"][1] - T9["VideoPrism-g"][0], 1),
                                  "videoprism_1KA_VideoCoCa": round(VP_T3_1KA["VideoCoCa-g"][1] - VP_T3_1KA["VideoCoCa-g"][0], 1),
                                  "videoprism_1KA_VideoPrism": round(VP_T3_1KA["VideoPrism-g"][1] - VP_T3_1KA["VideoPrism-g"][0], 1),
                                  "internvideo2_1B": round(T9["InternVideo2-1B"][1] - T9["InternVideo2-1B"][0], 1), "internvideo2_6B": round(T9["InternVideo2-6B"][1] - T9["InternVideo2-6B"][0], 1)}
res["internvideo2_6B_minus_baseline_on_matching_1KA"] = {"VideoPrism-g": {"T2V": round(55.9 - 52.7, 1), "V2T": round(53.7 - 51.7, 1)}, "VideoCoCa-g_(VideoPrism_reported)": {"T2V": round(55.9 - 43.9, 1), "V2T": round(53.7 - 45.4, 1)}}
res["internvideo2_6B_minus_baseline_as_printed_in_table9"] = {"VideoPrism-g": {"T2V": round(55.9 - 39.7, 1), "V2T": round(53.7 - 71.0, 1)}, "VideoCoCa-g": {"T2V": round(55.9 - 34.4, 1), "V2T": round(53.7 - 64.7, 1)}}
res["reading"] = ("표 9의 VideoCoCa-g·VideoPrism-g MSR-VTT 두 값은 모두 full 분할(2,990개)의 값이다(VideoPrism 표 18, VideoCoCa 자체 표와 일치, VideoCoCa T2V 34.4는 원 34.3과 0.1 다름). "
                  "InternVideo2 자체 행은 1K-A로 보인다. 같은 1K-A에서 VideoPrism-g는 52.7/51.7이라 V2T 비대칭이 없고, 표 9의 V2T 71.0 대 53.7(-17.3)은 분할 차이가 만든 값으로 읽힌다. "
                  "같은 이유로 T2V의 +16.2(55.9 대 39.7)도 1K-A 기준으로는 +3.2다. full 분할의 V2T는 영상 하나에 캡션 20개가 있어 맞는 후보가 많아 쉬워지는 것으로 추정(논문에서 확인하지 않음).")
Path(__file__).with_name("retrieval_protocol_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res["asymmetry_V2T_minus_T2V"]), res["internvideo2_6B_minus_baseline_on_matching_1KA"], res["table9_rows_match_full_split"])
