"""논문 본문 서술의 수치를 표에서 다시 계산한다(표 수치는 paper.txt에서 옮겨 적음). 결과: verify_results.json."""
import json
from pathlib import Path

OUT = Path(__file__).parent / "verify_results.json"
T1 = {  # 표 1: AP, AP50, AP75, APS, APM, APL, GFLOPS, FPS, params(M)
    "FRCNN-DC5": (39.0, 60.5, 42.3, 21.4, 43.5, 52.5, 320, 16, 166),
    "FRCNN-FPN": (40.2, 61.0, 43.8, 24.2, 43.5, 52.0, 180, 26, 42),
    "FRCNN-R101-FPN": (42.0, 62.5, 45.9, 25.2, 45.6, 54.6, 246, 20, 60),
    "FRCNN-DC5+": (41.1, 61.4, 44.3, 22.9, 45.9, 55.0, 320, 16, 166),
    "FRCNN-FPN+": (42.0, 62.1, 45.5, 26.6, 45.4, 53.4, 180, 26, 42),
    "FRCNN-R101-FPN+": (44.0, 63.9, 47.8, 27.2, 48.1, 56.0, 246, 20, 60),
    "DETR": (42.0, 62.4, 44.2, 20.5, 45.8, 61.1, 86, 28, 41),
    "DETR-DC5": (43.3, 63.1, 45.9, 22.5, 47.3, 61.1, 187, 12, 41),
    "DETR-R101": (43.5, 63.8, 46.4, 21.9, 48.0, 61.8, 152, 20, 60),
    "DETR-DC5-R101": (44.9, 64.7, 47.7, 23.7, 49.5, 62.3, 253, 10, 60),
}
T2 = {0: (36.7, 57.4, 16.8, 39.6, 54.2), 3: (40.1, 60.6, 18.5, 43.8, 58.6), 6: (40.6, 61.6, 19.9, 44.3, 60.2),
      12: (41.6, 62.1, 19.8, 44.9, 61.9)}  # AP, AP50, APS, APM, APL
T3 = [("none/none", 32.8, -7.8, 55.2, -6.5), ("sine input", 39.2, -1.4, 60.0, -1.6),
      ("learned attn", 39.6, -1.0, 60.7, -0.9), ("none/sine attn", 39.3, -1.3, 60.3, -1.4)]
T3_BASE = (40.6, 61.6)
T4 = [("class+L1", 35.8, -4.8, 57.3, -4.4), ("class+GIoU", 39.9, -0.7, 61.6, 0.0)]
T5 = {"PanopticFPN++ R50": (42.4, 49.2, 32.3), "UPSnet R50": (42.5, 48.6, 33.4), "UPSnet-M": (43.0, 48.9, 34.1),
       "PanopticFPN++ R101": (44.1, 51.0, 33.6), "DETR R50": (43.4, 48.2, 36.3), "DETR-DC5 R50": (44.6, 49.4, 37.3),
       "DETR-R101": (45.1, 50.5, 37.0)}


def main():
    r = {}
    d, f = T1["DETR"], T1["FRCNN-FPN+"]
    r["text_4.1"] = {"APL_diff_DETR_vs_FPN+": d[5] - f[5], "paper_text_APL": 7.8,
                     "APS_diff_DETR_vs_FPN+": d[3] - f[3], "paper_text_APS": -5.5,
                     "APL_diff_vs_FPN_nonplus": d[5] - T1["FRCNN-FPN"][5], "APS_diff_vs_FPN_nonplus": d[3] - T1["FRCNN-FPN"][3],
                     "AP_equal": d[0] == f[0]}
    r["text_4.1_R101"] = {"APL": T1["DETR-R101"][5] - T1["FRCNN-R101-FPN+"][5], "APS": T1["DETR-R101"][3] - T1["FRCNN-R101-FPN+"][3]}
    r["DC5_cost_ratio"] = {"gflops": 187 / 86, "paper_text": "overall 2x"}
    r["longer_schedule_gain"] = {"table1_vs_baseline_AP": 42.0 - 40.6, "paper_text": 1.5}
    r["table2_text"] = {"drop_AP_no_encoder": T2[6][0] - T2[0][0], "paper": 3.9, "drop_APL": T2[6][4] - T2[0][4], "paper_APL": 6.0}
    r["table3_delta_check"] = [{"row": n, "AP_delta_recomputed": round(ap - T3_BASE[0], 2), "paper": da,
                                "AP50_delta_recomputed": round(a5 - T3_BASE[1], 2), "paper_AP50": d5}
                               for n, ap, da, a5, d5 in T3]
    r["table4_delta_check"] = [{"row": n, "AP_delta_recomputed": round(ap - 40.6, 2), "paper": da,
                                "AP50_delta_recomputed": round(a5 - 61.6, 2), "paper_AP50": d5} for n, ap, da, a5, d5 in T4]
    r["table5_PQ_identity"] = {k: {"paper_PQ": pq, "(80 PQth + 53 PQst)/133": round((80 * th + 53 * st) / 133, 2)}
                               for k, (pq, th, st) in T5.items()}
    r["table5_text"] = {"stuff_PQ_gain_DETR_R50_vs_PanopticFPN++_R50": T5["DETR R50"][2] - T5["PanopticFPN++ R50"][2],
                        "things_PQ_gap_DETR_R50_vs_PanopticFPN++_R50": T5["DETR R50"][1] - T5["PanopticFPN++ R50"][1],
                        "mask_AP_gap_vs_PanopticFPN++_R50": 31.1 - 37.7, "paper_text_up_to": -8}
    r["table1_speed_per_gflop"] = {k: round(v[7] * v[6], 0) for k, v in T1.items()}
    r["fps_same_model"] = {"table1_DETR": 28, "table2_6_encoder_layers": 23, "text_4.2": 28}
    OUT.write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
