"""R1: ODinW-35의 데이터셋별 시험 이미지 수·범주 수(ELEVATER 논문 arXiv:2204.08790 부록 표 6, 출처 열은 전부 Roboflow)를
이 폴더의 표 12–14 값(odinw_tables.json)과 이름으로 이어 붙여 표본 수 공란을 채운다. 모델·데이터셋 다운로드 없음.
입력: .scratch/refs/elevater.txt (arXiv PDF를 pdftotext -layout으로 바꾼 것; 공개 저장소에는 없음), odinw_tables.json
출력: odinw_stats_results.json
"""
import json, math, re
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
txt = (HERE.parent / ".scratch" / "refs" / "elevater.txt").read_text()
rows = {}
for line in txt.splitlines():
    m = re.match(r"^\s*(\S.*?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+Roboflow\s*$", line)
    if m:
        name = re.sub(r"\s*\[\d+\]", "", m.group(1)).strip()
        rows[name] = dict(concepts=int(m.group(2)), train_img=int(m.group(3)), test_img=int(m.group(4)), train_reg=int(m.group(5)), test_reg=int(m.group(6)))
assert len(rows) == 35, len(rows)
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
OD = json.loads((HERE / "odinw_tables.json").read_text())
T, L = OD["table13_T_O365_GoldG_Cap4M"], OD["table14_L_O365_OI_GoldG_Cap4M_COCO_RefC"]
# 이름 대응(표 12–14의 이름 -> ELEVATER 표 6의 이름)
ALIAS = {"BCCD_BCCD": "BCCD", "DroneControl_Drone_Control": "DroneControl", "Raccoon_Raccoon": "Raccoon", "PKLot_640": "PKLot640",
         "ChessPiece": "ChessPieces", "dice_mediumColor": "Dice", "openPoetryVision": "OpenPoetryVision", "pistols": "Pistols",
         "plantdoc": "Plantdoc", "pothole": "Pothole", "selfdrivingCa": "SelfDrivingCar", "thermalDogsAndPeople": "ThermalDogsAndPeople",
         "websiteScreenshots": "WebsiteScreenshots", "boggleBoards": "BoggleBoards", "AerialMaritimeDrone_large": "AerialMaritimeDrone(large)",
         "AerialMaritimeDrone_tiled": "AerialMaritimeDrone(tiled)", "EgoHands_generic": "EgoHands(generic)", "EgoHands_specific": "EgoHands(specific)",
         "OxfordPets_by-breed": "OxfordPets(breed)", "OxfordPets_by-species": "OxfordPets(species)", "brackishUnderwater": "BrackishUnderwater"}
by_norm = {norm(k): k for k in rows}
joined, missing = {}, []
for k in T:
    key = ALIAS.get(k, k)
    key = key if key in rows else by_norm.get(norm(key))
    if key is None:
        missing.append(k); continue
    joined[k] = dict(rows[key], ap_T=T[k], ap_L=L[k], diff=round(L[k] - T[k], 2))
res = {"n_datasets_in_elevater_table6": len(rows), "n_joined": len(joined), "unmatched": missing,
       "source_column_values": ["Roboflow"], "assumption": "ODinW 평가 분할을 ELEVATER 표 6의 시험 분할로 가정(저자들이 어느 분할로 쟀는지 논문에 적히지 않음)"}
test = np.array([v["test_img"] for v in joined.values()]); reg = np.array([v["test_reg"] for v in joined.values()])
res["test_images"] = {"total": int(test.sum()), "median": float(np.median(test)), "min": int(test.min()), "max": int(test.max()),
                      "n_le_20": int((test <= 20).sum()), "n_le_50": int((test <= 50).sum()), "n_ge_1000": int((test >= 1000).sum())}
res["test_regions"] = {"total": int(reg.sum()), "median": float(np.median(reg)), "n_le_100": int((reg <= 100).sum())}
sus = ["ShellfishOpenImages", "VehiclesOpenImages", "PascalVOC"]
res["suspect_overlap_datasets"] = {k: {kk: joined[k][kk] for kk in ("concepts", "train_img", "test_img", "train_reg", "test_reg", "ap_T", "ap_L", "diff")} for k in sus}
res["suspect_share_of_test_images"] = float(sum(joined[k]["test_img"] for k in sus) / test.sum())
# 데이터셋 평균(AP 단순 평균)과 시험 이미지 수 가중 평균
apT = np.array([v["ap_T"] for v in joined.values()]); apL = np.array([v["ap_L"] for v in joined.values()])
w = test / test.sum()
res["mean_ap"] = {"T_unweighted": float(apT.mean()), "L_unweighted": float(apL.mean()), "T_weighted_by_test_images": float((w * apT).sum()),
                  "L_weighted_by_test_images": float((w * apL).sum())}
# 시험 이미지 수가 적은 데이터셋의 L-T 차이가 더 흔들리는가: 로그 이미지 수와 |차이|의 스피어만 상관
diff = np.array([v["diff"] for v in joined.values()])
rho = stats.spearmanr(np.log(test), np.abs(diff))
res["spearman_logtest_vs_absdiff"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
# 이미지 수 하위 절반과 상위 절반에서 |차이| 평균
med = np.median(test)
res["abs_diff_by_size_half"] = {"small_half_mean_abs_diff": float(np.abs(diff[test <= med]).mean()), "large_half_mean_abs_diff": float(np.abs(diff[test > med]).mean()),
                                "n_small": int((test <= med).sum()), "n_large": int((test > med).sum())}
# Shellfish 한 데이터셋의 AP 이득 +32.91이 58장·116개 상자에서 나온 값: 이항 근사 표준오차(정확도류 값이 아니라 AP이므로 상자 수 기반 대략치)
n_reg = joined["ShellfishOpenImages"]["test_reg"]
res["shellfish_rough_se_points"] = {"test_regions": n_reg, "binomial_sd_at_p0.5_pts": float(100 * math.sqrt(0.25 / n_reg)),
                                    "note": "AP는 이항 비율이 아니라 보정 없는 대략치이며 자릿수(약 4–5점)만 알려 준다. 상자 116개 안에서 +32.9는 이 크기의 6배를 넘는다."}
res["per_dataset"] = joined
(HERE / "odinw_stats_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k != "per_dataset"}, indent=1, ensure_ascii=False))
