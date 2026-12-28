"""R8: BootsTAPIR(arXiv:2402.00847) 표 1·2와 TAPNext(arXiv:2504.05579) 표 1의 TAPIR 행이 TAPIR 논문(arXiv:2306.08637)
표 2·3의 값을 옮긴 것인지 칸 단위로 센다(표 값 옮겨 적기). 칸 = (AJ, δavg, OA) 하나."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
# TAPIR 논문(Panning MOVi-E 행). 표 2(strided), 표 3(query-first)
tapir = {
 "strided": {"Kinetics": (57.2, 70.1, 87.8), "DAVIS": (61.3, 73.6, 88.8), "RGB-S": (62.7, 74.6, 91.6)},
 "first":   {"Kinetics": (49.6, 64.2, 85.0), "DAVIS": (56.2, 70.0, 86.5), "RGB-S": (55.5, 69.7, 88.0)},
}
# BootsTAPIR 표 1(strided), 표 2(query-first; 세 번째 데이터셋이 RGB-S가 아니라 RoboTAP)
boots = {
 "strided": {"Kinetics": (57.2, 70.1, 87.8), "DAVIS": (61.3, 73.6, 88.8), "RGB-S": (62.7, 74.6, 91.6)},
 "first":   {"Kinetics": (49.6, 64.2, 85.0), "DAVIS": (56.2, 70.0, 86.5), "RoboTAP": (59.6, 73.4, 87.0)},
}
# TAPNext 표 1: DAVIS first, DAVIS strided, Kinetics first, Kinetics strided
tapnext = {"first": {"DAVIS": (58.5, 70.0, 86.5), "Kinetics": (49.6, 64.2, 85.0)},
           "strided": {"DAVIS": (61.3, 73.6, 88.8), "Kinetics": (57.2, 70.1, 87.8)}}
tapnext_online_tapir_first = {"DAVIS": (56.2, 70.0, 86.5), "Kinetics_AJ_only": 51.5}

def count(src, ref):
    same, diff, new = [], [], []
    for mode, d in src.items():
        for ds, v in d.items():
            r = ref[mode].get(ds)
            if r is None:
                new.append(f"{mode}/{ds}")
                continue
            for name, a, b in zip(("AJ", "δavg", "OA"), v, r):
                (same if abs(a - b) < 1e-9 else diff).append(f"{mode}/{ds}/{name}" + ("" if abs(a - b) < 1e-9 else f" {a} 대 {b}"))
    return {"같은 칸": len(same), "다른 칸": diff, "TAPIR 논문에 없는 데이터셋": new}

out = {"BootsTAPIR 대 TAPIR 논문": count(boots, tapir), "TAPNext 대 TAPIR 논문": count(tapnext, tapir),
       "TAPNext의 'Online TAPIR' 행(DAVIS first)": {"TAPIR 논문과 같은 3칸": tapnext_online_tapir_first["DAVIS"] == tapir["first"]["DAVIS"]},
       "TAPIR 공식 README 표 값(02 §인용)": {"DAVIS first AJ": 58.5, "DAVIS strided AJ": 63.3, "Kinetics first AJ": 50.0}}
json.dump(out, open(os.path.join(HERE, "baseline_provenance_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
