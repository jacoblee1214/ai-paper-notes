"""SAM 2 (arXiv:2408.00714v2) 표 재계산과 표본 오차 점검. 표준 라이브러리만 쓴다.

실행: python3 analysis/verify_tables.py   -> analysis/verify_tables_results.json
모든 입력 수치는 논문 표(괄호 안 표 번호)에서 옮긴 것이다. 영상 수는 논문 표 3, 표 16, 본문 §5.2, 공식 저장소
sav_dataset/README.md 에서 가져왔고, 논문에 없는 값은 EXTERNAL 로 표시했다(외부 지식, 미확인).
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("verify_tables_results.json")
R = {}

# ---------------------------------------------------------------- 1. 데이터 엔진 (표 1, 표 2, §5.1)
t1 = {"P1": dict(sec=37.8, edited=100.0, clicks=4.80, align=None),
      "P2": dict(sec=7.4, edited=23.25, clicks=3.61, align=86.4),
      "P3": dict(sec=4.5, edited=19.04, clicks=2.68, align=89.1)}
R["table1_speedup"] = {
    "P1/P2 (논문 ~5.1x)": round(37.8 / 7.4, 3),
    "P1/P3 (논문 8.4x)": round(37.8 / 4.5, 3),
}
# 통제 실험 표본: 169 영상, 452 masklet (§E.2.2). Phase 3 정렬 89.1 vs Phase 2 86.4 의 차이를 masklet 수로 본다.
# 정렬 점수의 분모(마스크 수)는 논문에 없다. 가정: 분모 = masklet 452 개(보수적으로 영상 169 개도 계산).
for label, n in (("n=452 masklet", 452), ("n=169 영상", 169)):
    p1, p2 = 0.864, 0.891
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    R.setdefault("table1_alignment_gap", {})[label] = {
        "diff_pp": round((p2 - p1) * 100, 2), "se_pp": round(se * 100, 2), "z_unpaired": round((p2 - p1) / se, 2)}
R["table1_note"] = ("정렬 점수의 분모(마스크 수)가 없어 비짝지음 이항 근사로 상한만 본다. 같은 객체를 세 집단이 "
                    "주석했으므로 실제는 짝지음이고 더 작은 SE 가 가능하다. 기준(Phase 1)과의 자기 일치도는 없다.")

t2 = [("VOS+SA-1B", 50.0, 62.5), ("+Phase1", 53.0, 66.9), ("+Phase2", 58.8, 70.9),
      ("+Phase3", 62.5, 71.2), ("+Auto", 63.2, 71.5)]
R["table2_increments"] = [
    {"step": t2[i][0], "dSAVval": round(t2[i][1] - t2[i - 1][1], 1), "d9zs": round(t2[i][2] - t2[i - 1][2], 1)}
    for i in range(1, len(t2))]
R["table2_total_gain"] = {"SA-V val": round(t2[-1][1] - t2[0][1], 1), "9 zero-shot": round(t2[-1][2] - t2[0][2], 1)}

# ---------------------------------------------------------------- 2. SA-V 규모 (표 3, §5.2, 부록 E, 공식 README)
sav = dict(videos_k=50.9, masklets_manual_k=190.9, masklets_auto_k=451.7, masklets_total_k=642.6,
           masks_manual_m=10.0, masks_total_m=35.5, frames_m=4.2, hours=196.0)
R["sav_arith"] = {
    "manual+auto masklets (190.9+451.7)": round(190.9 + 451.7, 1),
    "auto masks = 35.5M-10.0M": round(35.5 - 10.0, 1),
    "masks/masklet manual": round(10.0e6 / 190.9e3, 1),
    "masks/masklet auto": round(25.5e6 / 451.7e3, 1),
    "masks/masklet total": round(35.5e6 / 642.6e3, 1),
    "53x = 35.5M / UVO-dense 667.1K masks": round(35.5e6 / 667.1e3, 1),
    "15x = 10.0M / UVO-dense 667.1K masks": round(10.0e6 / 667.1e3, 1),
    "frames/hr/3600 = fps": round(4.2e6 / (196.0 * 3600), 2),
    "mean duration s = 196h/50.9K": round(196.0 * 3600 / 50.9e3, 2),
    "frames per video at 6 fps annotated": round(4.2e6 / 50.9e3, 1),
    "frames if counted at 24 fps (M)": round(196.0 * 3600 * 24 / 1e6, 1),
}
# 공식 README: train 50,583 영상 / 642,036 masklet(auto 451,720, manual 190,316), val 155/293, test 150/278
repo = dict(train_videos=50583, train_masklets=642036, auto=451720, manual=190316,
            val_videos=155, val_masklets=293, test_videos=150, test_masklets=278)
R["sav_paper_vs_repo"] = {
    "videos train+val+test": repo["train_videos"] + 155 + 150,
    "paper 50.9K": 50900,
    "masklets train+val+test": repo["train_masklets"] + 293 + 278,
    "paper 642.6K": 642600,
    "manual train+val+test": repo["manual"] + 293 + 278,
    "paper manual 190.9K": 190900,
    "auto (train only)": repo["auto"], "paper auto 451.7K": 451700,
}
R["sav_note"] = ("논문 표 3의 SA-V 규모(50.9K 영상, 642.6K masklet)는 공개 train 에 val(155/293)과 test(150/278)를 "
                 "더한 값과 반올림 안에서 일치한다. 즉 학습 규모는 50,583 영상, 642,036 masklet 이다.")
# 프레임 수는 6 fps 주석 프레임이다(README: 24 fps 영상에서 4 프레임마다). 데이터셋 간 프레임 수 비교는 fps 가 다르다.
R["annotation_labor_whatif"] = {
    "가정": "수동 마스크 10.0M 전부를 프레임당 시간(표 1)으로 주석했다면. 객체당 프레임 시간으로 단순 환산.",
    "phase1_hours": round(10.0e6 * 37.8 / 3600),
    "phase3_hours": round(10.0e6 * 4.5 / 3600),
    "ratio": round(37.8 / 4.5, 2),
    "주의": "표 1은 169 영상 452 masklet 통제 실험이고, 실제 수집 시간은 논문에 없다. 상한이 아니라 규모 감각용.",
}
mix = {"released mix (SA-1B/SA-V/Internal)": [15.2, 70.0, 14.8], "with VOS datasets": [1.3, 9.4, 9.2, 15.5, 49.5, 15.1]}
R["data_mix_sums"] = {k: round(sum(v), 1) for k, v in mix.items()}

# ---------------------------------------------------------------- 3. 이미지 분할 (표 5, 표 15, 그림 15)
# 열: SA-23 All, SA-23 Image, SA-23 Video, 14 new video (1-click mIoU), FPS
t15 = {
    "SAM ViT-B": (55.9, 57.4, 54.0, 54.5, 76.7),
    "SAM ViT-H": (58.1, 60.8, 54.5, 59.1, 21.7),
    "HQ-SAM ViT-B": (53.9, 56.3, 50.7, 54.5, 73.5),
    "HQ-SAM ViT-H": (59.1, 61.8, 55.7, 58.9, 21.4),
    "SAM2 B+ SA-1B": (58.9, 60.8, 56.4, 56.6, 130.1),
    "SAM2 L SA-1B": (60.0, 62.0, 57.4, 58.5, 61.4),
    "SAM2 B+ mix": (61.9, 63.3, 60.1, 69.6, 130.1),
    "SAM2 L mix": (63.6, 64.7, 62.2, 71.1, 61.4),
}
# SA-23 = 이미지 도메인 n_i 개 + 영상 도메인 n_v 개. All = (n_i*Image + n_v*Video)/23 에서 n_v 를 푼다.
nv = {}
for k, (a, im, vi, _, _) in t15.items():
    nv[k] = round(23 * (im - a) / (im - vi), 2) if im != vi else None
R["sa23_video_count_implied"] = nv
best_nv = 10
R["sa23_all_recomputed (13 image + 10 video)"] = {
    k: round((13 * v[1] + 10 * v[2]) / 23, 2) for k, v in t15.items()} | {"_reported": {k: v[0] for k, v in t15.items()}}
R["speed_ratios"] = {
    "SAM2 B+ / SAM-H (논문 '6x')": round(130.1 / 21.7, 2),
    "SAM2 L / SAM-H (논문 '3.4x faster')": round(61.4 / 21.7, 2),
    "SAM2 L / SAM-B (논문 '1.5x faster')": round(61.4 / 76.7, 2),
    "SAM2 B+ / SAM-B": round(130.1 / 76.7, 2),
}
R["table5_deltas_1click"] = {
    "B+ SA-1B vs SAM-H: SA-23 All": round(58.9 - 58.1, 1),
    "B+ SA-1B vs SAM-H: SA-23 Image": round(60.8 - 60.8, 1),
    "B+ SA-1B vs SAM-H: SA-23 Video": round(56.4 - 54.5, 1),
    "B+ SA-1B vs SAM-H: 14 new video": round(56.6 - 59.1, 1),
    "B+ mix vs SAM-H: SA-23 All": round(61.9 - 58.1, 1),
    "B+ mix vs SAM-H: 14 new video": round(69.6 - 59.1, 1),
    "text says 'average accuracy 61.4% on 23 datasets' but Table 5/15 B+ mix": 61.9,
}
# 그림 15: 데이터셋별 1-click mIoU 차이 (SAM 2 - SAM). 값은 논문 그림 15의 막대 끝 숫자(37개).
fig15 = {"DH OCM": 41.1, "EndoVis": 19.7, "FBMS": 18.1, "TrashCan": 16.9, "OVIS": 16.5, "LVOSv2": 15.5,
         "DRAM": 11.7, "UVO": 10.4, "ESD": 9.5, "LV-VIS": 7.4, "EgoHOS": 6.6, "PIDRay": 6.5, "iShape": 5.2,
         "STREETS": 5.1, "Plittersdorf": 4.7, "VIPSeg": 4.6, "Virtual KITTI": 4.6, "DOORS": 4.5,
         "ZeroWaste-f": 4.4, "NDD20": 4.0, "Ego-Exo4D": 3.6, "CFD": 3.6, "IBD": 3.4, "VISOR": 3.2,
         "VOST": 3.0, "LCT": 2.6, "GTEA": 2.1, "WoodScape": 1.3, "BBBC038v1": 0.9, "ADE20K": 0.6,
         "Hypersim": 0.1, "LVIS": -0.4, "TimberSeg": -0.6, "Cityscapes": -1.7, "HT1080WT": -3.4,
         "PPDLS": -4.8, "NDISPark": -6.6}
new14 = ["LCT", "VOST", "LV-VIS", "FBMS", "Virtual KITTI", "CFD", "VIPSeg", "DH OCM", "EndoVis", "ESD", "UVO",
         "Ego-Exo4D", "LVOSv2", "HT1080WT"]
sa23 = [k for k in fig15 if k not in new14]
pos = [k for k, v in fig15.items() if v > 0]
neg = [k for k, v in fig15.items() if v < 0]
mean = lambda ks: sum(fig15[k] for k in ks) / len(ks)
R["fig15"] = {
    "n": len(fig15), "n_positive": len(pos), "n_negative": len(neg), "paper_text_says_better_on": 29,
    "negative": {k: fig15[k] for k in neg}, "max": max(fig15.values()), "paper_text_says_up_to": 53.9,
    "mean_delta_14_new_video": round(mean(new14), 2), "n_new14": len(new14),
    "mean_delta_SA23 (23)": round(mean(sa23), 2), "n_sa23": len(sa23),
    "mean_delta_all_37": round(mean(list(fig15)), 2),
    "excluding_OVIS_not_zero_shot_positive": len([k for k in pos if k != "OVIS"]),
    "table15_delta_14new_B+mix": round(69.6 - 59.1, 2), "table15_delta_SA23_B+mix": round(61.9 - 58.1, 2),
    "table15_delta_14new_B+SA1B": round(56.6 - 59.1, 2), "table15_delta_SA23_B+SA1B": round(58.9 - 58.1, 2),
}
R["fig15_note"] = ("그림 15의 37개 차이로 평균을 내면 14개 신규 영상 데이터셋 +%.1f, SA-23 +%.1f 이다. 표 15의 SA-1B 만 학습한 "
                   "B+ (영상 -2.5, SA-23 +0.8) 와도, 혼합 학습 B+ (영상 +10.5, SA-23 +3.8) 와도 정확히 맞지 않는다. "
                   "그림 15가 어느 모델인지 캡션에 없다." % (mean(new14), mean(sa23)))
# 표 5 데이터셋 평균은 데이터셋 비가중 평균이다(23개, 14개). 큰 이득이 소수 데이터셋(DH OCM 41.1)에서 나온다.
d = sorted(fig15.values(), reverse=True)
R["fig15_concentration"] = {
    "top1 share of positive sum": round(d[0] / sum(v for v in d if v > 0), 3),
    "mean of 37 without DH OCM": round((sum(d) - 41.1) / 36, 2),
    "median delta": sorted(d)[len(d) // 2],
}

# ---------------------------------------------------------------- 4. 영상 분할 표 6 / 표 17: 내부 일관성
# 표 17 (J&F, J, F) 행. J&F 는 (J+F)/2 여야 한다.
t17a = {  # SA-V val, SA-V test: (J&F, J, F)
    "STCN": ((61.0, 57.4, 64.5), (62.5, 59.0, 66.0)), "SwinB-AOT-L": ((51.1, 46.4, 55.7), (50.3, 46.0, 54.6)),
    "SwinB-DeAOT-L": ((61.4, 56.6, 66.2), (61.8, 57.2, 66.3)), "RDE": ((51.8, 48.4, 55.2), (53.9, 50.5, 57.3)),
    "XMem": ((60.1, 56.3, 63.9), (62.3, 58.9, 65.8)), "SimVOS-B": ((44.2, 40.0, 48.3), (44.1, 40.5, 47.7)),
    "DEVA": ((55.4, 51.5, 59.2), (56.2, 52.4, 60.1)), "Cutie-base": ((60.7, 57.7, 63.7), (62.7, 59.7, 65.7)),
    "Cutie-base+": ((61.3, 58.3, 64.4), (62.8, 59.8, 65.8)), "SAM2 B+": ((76.8, 73.4, 80.1), (77.0, 73.5, 80.5)),
    "SAM2 L": ((77.9, 74.5, 81.3), (78.4, 74.9, 82.0)), "SAM2 T (‡)": ((75.2, 71.7, 78.7), (76.5, 72.9, 80.1)),
    "SAM2 S (‡)": ((77.0, 73.6, 80.5), (76.6, 73.0, 80.2)), "SAM2 B+ (‡)": ((77.5, 74.1, 80.9), (78.2, 74.8, 81.7)),
    "SAM2 L (‡)": ((78.6, 75.3, 82.0), (79.5, 76.0, 83.0)),
}
bad = []
for k, (v, t) in t17a.items():
    for tag, (jf, j, f) in (("val", v), ("test", t)):
        if abs((j + f) / 2 - jf) > 0.051:
            bad.append((k, tag, jf, round((j + f) / 2, 2)))
R["table17a_JF_vs_mean(J,F)_violations(>0.05)"] = bad
# 표 17(d) MOSE/DAVIS/YTVOS: G = mean(Js, Fs, Ju, Fu)
t17d_G = {"STCN": (82.7, 81.1, 85.4, 78.2, 85.9), "SwinB-AOT-L": (84.5, 84.0, 88.8, 78.4, 86.7),
          "SwinB-DeAOT-L": (86.1, 85.3, 90.2, 80.4, 88.6), "RDE": (81.9, 81.1, 85.5, 76.2, 84.8),
          "XMem": (85.6, 84.1, 88.5, 81.0, 88.9), "DEVA": (85.4, 84.9, 89.4, 79.6, 87.8),
          "Cutie-base": (87.0, 86.0, 90.5, 82.0, 89.6), "Cutie-base+": (87.5, 86.3, 90.6, 82.7, 90.5),
          "SAM2 B+": (88.6, 87.1, 91.6, 83.9, 91.9), "SAM2 L": (89.3, 87.5, 92.0, 84.8, 92.8),
          "SAM2 T (‡)": (87.4, 85.7, 90.1, 82.7, 91.1), "SAM2 S (‡)": (88.0, 85.9, 90.2, 83.9, 91.9),
          "SAM2 B+ (‡)": (88.2, 86.1, 90.6, 84.0, 92.1), "SAM2 L (‡)": (88.8, 86.5, 91.0, 84.7, 92.8)}
R["table17d_G_vs_mean4_violations(>0.1)"] = [
    (k, v[0], round(sum(v[1:]) / 4, 2)) for k, v in t17d_G.items() if abs(sum(v[1:]) / 4 - v[0]) > 0.1]
# 표 6 과 표 17 의 SAM 2 행이 같은가 (표 6: MOSE, DAVIS, LVOS, SA-V val, SA-V test, YTVOS)
t6 = {"SAM2 B+": (76.6, 90.2, 78.0, 76.8, 77.0, 88.6), "SAM2 L": (77.9, 90.7, 78.0, 77.9, 78.4, 89.3)}
t17 = {"SAM2 B+": (76.6, 90.2, 78.0, 76.8, 77.0, 88.6), "SAM2 L": (77.9, 90.7, 78.0, 77.9, 78.4, 89.3)}
R["table6_equals_table17"] = {k: t6[k] == t17[k] for k in t6}
R["table6_LVOS_B+_equals_L"] = "표 6, 17(b): Hiera-B+ 와 Hiera-L 의 LVOS val 이 78.0 / 73.2 / 82.7 로 세 지표 모두 동일(표 17(b))"
# 공식 README 의 SAM 2 (7월) 와 논문 표 6: SA-V test, MOSE val, LVOS v2
R["readme_vs_paper_SAV_test"] = {
    "paper B+/L (SAM 2, 표 6)": (77.0, 78.4), "readme sam2_hiera B+/L": (74.7, 76.0),
    "readme sam2.1 B+/L": (78.2, 79.5), "paper ‡ B+/L (표 17a)": (78.2, 79.5)}
R["readme_vs_paper_note"] = ("논문 표 6 의 SA-V test 77.0 / 78.4 는 공식 README 의 7월 체크포인트(74.7 / 76.0)와 다르고, "
                              "9월 SAM 2.1 체크포인트(78.2 / 79.5)와 논문 표 17(a) ‡ 행(78.2 / 79.5)은 일치한다. "
                              "즉 논문 v2 의 본 표는 'improved version'(§1 각주)이고 README 의 첫 릴리스와 다르다.")

# ---------------------------------------------------------------- 5. 표본 오차 (영상 수 기준)
# 영상·masklet 수: SA-V val/test 논문 §5.2, LVOSv2 val 표 16(136). 나머지는 EXTERNAL(외부 지식, 미확인).
bench = {
    "DAVIS 2017 val": dict(videos=30, objects=59, src="EXTERNAL(DAVIS 2017 표준 분할)"),
    "MOSE val": dict(videos=311, objects=None, src="EXTERNAL(MOSE 논문)"),
    "LVOS val (v1)": dict(videos=50, objects=None, src="EXTERNAL(LVOS 논문)"),
    "LVOSv2 val": dict(videos=136, objects=225, src="논문 표 16"),
    "SA-V val": dict(videos=155, objects=293, src="논문 §5.2"),
    "SA-V test": dict(videos=150, objects=278, src="논문 §5.2"),
    "YTVOS 2019 val": dict(videos=507, objects=None, src="EXTERNAL(YouTube-VOS 2019)"),
}
# (SAM2 B+ vs 최고 기존 방법, 표 6)
gaps = {"DAVIS 2017 val": (90.2, 88.1, "Cutie-base+"), "MOSE val": (76.6, 71.7, "Cutie-base+"),
        "LVOS val (v1)": (78.0, 66.0, "Cutie-base"), "SA-V val": (76.8, 61.4, "SwinB-DeAOT"),
        "SA-V test": (77.0, 62.8, "Cutie-base+"), "YTVOS 2019 val": (88.6, 87.5, "Cutie-base+")}
# 영상(또는 객체) 단위 짝지음 차이의 표준편차 sigma_d 를 가정한다. J&F 는 0~100 이고 객체 단위 편차가 크다.
R["se_sensitivity"] = {}
for name, (a, b, ref) in gaps.items():
    b_ = bench[name]
    n = b_["objects"] or b_["videos"]
    unit = "객체" if b_["objects"] else "영상"
    # 영상 안 객체들은 상관이 있으므로 보수적으로 영상 수를 쓴다.
    n_cons = b_["videos"]
    row = {"gap": round(a - b, 1), "vs": ref, "n_videos": b_["videos"], "n_objects": b_["objects"], "src": b_["src"]}
    for sd in (8, 12, 16, 20):
        se = sd / math.sqrt(n_cons)
        row[f"z(sd={sd}, n=영상수)"] = round((a - b) / se, 2)
    R["se_sensitivity"][name] = row
# SAM 2 B+ vs L (같은 표 6)
R["se_sensitivity_B+_vs_L"] = {}
for name, (b_, l_) in {"DAVIS 2017 val": (90.2, 90.7), "MOSE val": (76.6, 77.9), "SA-V val": (76.8, 77.9),
                       "SA-V test": (77.0, 78.4), "YTVOS 2019 val": (88.6, 89.3), "LVOS val (v1)": (78.0, 78.0)}.items():
    n = bench[name]["videos"]
    R["se_sensitivity_B+_vs_L"][name] = {"gap": round(l_ - b_, 1), **{f"z(sd={sd})": round((l_ - b_) / (sd / math.sqrt(n)), 2)
                                                                    for sd in (8, 12, 16, 20)}}
# DAVIS 에서 z>=2 가 되려면 필요한 sigma_d
R["davis_required_sd_for_z2"] = round(2.1 * math.sqrt(30) / 2, 2)
R["davis_note"] = ("DAVIS 2017 val 은 30 영상이다. 짝지음 차이 SD 가 5.8 점 이하여야 +2.1(Cutie-base+ 대비) 이 z≥2 이다. "
                   "이 SD 는 객체 단위 J&F 의 흩어짐(보통 10점 이상)을 보면 작은 값이라 DAVIS 의 큰 모델 순위는 구별되지 않는다.")

# ---------------------------------------------------------------- 6. 17 영상 데이터셋 가중 (표 16, 표 4)
t16 = {"LV-VIS": 690, "DH OCM": 213, "VOST": 635, "Cityscapes-VPS": 209, "CFD": 5, "PUMaVOS": 24, "VISOR": 921,
       "HT1080WT": 60, "FBMS": 45, "Virtual KITTI 2": 996, "EndoVis 2018": 15, "LCT": 12, "LVOSv2": 136, "UVO": 54,
       "EgoExo4d": 1185, "VIPSeg": 152, "ESD": 135}
tot = sum(t16.values())
small4 = ["CFD", "LCT", "EndoVis 2018", "PUMaVOS"]
dense9 = ["EndoVis 2018", "ESD", "LVOSv2", "LV-VIS", "UVO", "VOST", "PUMaVOS", "Virtual KITTI 2", "VIPSeg"]
d9 = sum(t16[k] for k in dense9)
R["table16"] = {
    "n_datasets": len(t16), "total_videos": tot, "min": min(t16.values()), "max": max(t16.values()),
    "smallest4_video_share_pct": round(100 * sum(t16[k] for k in small4) / tot, 2),
    "smallest4_weight_in_unweighted_mean_pct": round(100 * len(small4) / 17, 2),
    "dense9_videos": d9, "dense9_masklets (표 16)": 1638 + 2536 + 882 + 26 + 29 + 225 + 311 + 1457 + 814,
    "largest3_video_share_pct": round(100 * sum(sorted(t16.values())[-3:]) / tot, 1),
    "effective_n_datasets (1/sum w^2 by videos)": round(1 / sum((v / tot) ** 2 for v in t16.values()), 2),
}
R["table16_note"] = ("표 4(17개), 그림 5(9개) 의 평균은 데이터셋 비가중 평균이다. 영상 수가 5개(CFD)에서 1,185개(EgoExo4d)까지 "
                     "다르고, 가장 작은 4개 데이터셋(영상 56개, 전체의 %.1f%%)이 평균의 %.1f%% 를 차지한다. 데이터셋별 값은 그림 12-14 "
                     "막대에만 있어 표본 가중 평균은 재계산하지 못했다." % (
                         R["table16"]["smallest4_video_share_pct"], R["table16"]["smallest4_weight_in_unweighted_mean_pct"]))

# ---------------------------------------------------------------- 7. 그림 5 판독값과 '3배 적은 상호작용'
# 그림 5의 점을 눈금에서 읽은 근사값(±0.5). 프레임 수 1..8, 3클릭.
fig5 = {
    "offline": {"SAM2": [75.0, 77.2, 78.8, 80.6, 81.5, 82.5, 83.2, 84.0],
                "SAM+Cutie": [69.1, 72.2, 74.0, 75.2, 75.9, 76.7, 77.0, 77.3],
                "SAM+XMem++": [67.3, 70.3, 71.1, 71.9, 72.6, 73.2, 73.3, 73.7]},
    "online": {"SAM2": [75.0, 77.0, 78.8, 79.8, 81.0, 81.9, 82.4, 82.7],
               "SAM+Cutie": [69.1, 71.3, 73.4, 74.1, 75.0, 75.6, 76.2, 76.9],
               "SAM+XMem++": [67.3, 70.8, 72.3, 73.4, 73.9, 74.4, 74.8, 75.1]},
}


def frames_needed(curve, target):
    for i, v in enumerate(curve, 1):
        if v >= target:
            return i
    return None  # 8 프레임 안에서 도달 못함


R["fig5_reading_caveat"] = "그림 5에 수치 표가 없어 눈금에서 읽음(±0.5). 아래 비율은 근사이며 기준선이 8프레임에서 포화하지 않았으면 비율은 하한이다."
R["fig5_interaction_ratio"] = {}
for mode, d in fig5.items():
    for base in ("SAM+Cutie", "SAM+XMem++"):
        row = {}
        for n in (1, 2, 3):
            tgt = d["SAM2"][n - 1]
            need = frames_needed(d[base], tgt)
            row[f"SAM2 {n}프레임({tgt}) -> {base} 필요 프레임"] = need if need else ">8"
        R["fig5_interaction_ratio"][f"{mode}/{base}"] = row
R["fig5_gap_at_equal_frames"] = {
    mode: {base: [round(a - b, 1) for a, b in zip(d["SAM2"], d[base])] for base in ("SAM+Cutie", "SAM+XMem++")}
    for mode, d in fig5.items()}

# ---------------------------------------------------------------- 8. 표 4 / 표 14 / 표 7 / 표 8 / 표 9 산술
t4 = {"SAM+XMem++": (56.9, 68.4, 70.6, 67.6, 72.7), "SAM+Cutie": (56.7, 70.1, 72.2, 69.4, 74.1),
      "SAM 2": (64.7, 75.3, 77.6, 74.4, 79.3)}
R["table4_gap_vs_Cutie"] = {k: round(t4["SAM 2"][i] - t4["SAM+Cutie"][i], 1)
                            for i, k in enumerate(["1-click", "3-click", "5-click", "box", "GT mask"])}
R["table4_note"] = "1클릭에서 격차가 가장 크고(+8.0) 마스크 프롬프트에서 가장 작다(+5.2). 프롬프트가 강할수록 SAM 2 의 이득은 줄지만 사라지지 않는다."
t7 = {1: (48.1, 60.2, 76.9, 59.7, 45.4), 7: (50.0, 63.2, 77.6, 62.5, 54.8), 11: (61.8, 74.4, 78.5, 71.8, 55.7),
      12: (63.1, 73.7, 79.0, 71.6, 58.9), 3: (63.0, 72.6, 72.8, 69.7, 53.0), 4: (62.9, 73.2, 73.6, 69.7, 58.6)}
R["table7"] = {
    "row11 - row1, 9 zero-shot (논문 +12.1)": round(71.8 - 59.7, 1),
    "row11 - row1, SA-V val": round(61.8 - 48.1, 1),
    "row3 (SA-V only) vs row11 (VOS+Internal+SA-V): 9 zero-shot": round(71.8 - 69.7, 1),
    "row1 VOS only: MOSE dev vs row3": round(76.9 - 72.8, 1),
    "SA-1B 추가 효과 (row3->4, row5->6, row9->10, row11->12): SA-23": [round(58.6 - 53.0, 1), round(58.6 - 55.8, 1),
                                                                    round(57.3 - 51.0, 1), round(58.9 - 55.7, 1)],
    "SA-1B 추가 효과 9 zero-shot": [round(69.7 - 69.7, 1), round(71.6 - 70.9, 1), round(70.3 - 69.9, 1), round(71.6 - 71.8, 1)],
}
R["table8"] = {"50k most edited - random: SA-V val": round(66.2 - 63.7, 1), "full 190k - 50k most edited: SA-V val": round(69.9 - 66.2, 1),
               "9 zero-shot differences": [round(69.2 - 68.7, 1), round(70.8 - 69.2, 1)],
               "note": "SA-V val 의 큰 차이는 같은 분포의 학습 데이터 효과이고, 9 zero-shot 에서는 0.5점."}
# 표 9 의 속도(상대 처리량)와 비용 모델의 비교는 arch_cost.py 에서
t12_global = {"T": (5, 7, 9), "S": (7, 10, 13), "B+": (12, 16, 20), "L": (23, 33, 43)}
R["table12_global_blocks"] = {k: list(v) for k, v in t12_global.items()}
R["mem_bank_slots"] = "코드: num_maskmem=7 (= 조건 프레임 1 + 직전 6 프레임), 논문 §A 'default 6 past frames' 와 일치"
R["training_compute_check"] = {
    "256 A100 x 108 h (표 18) GPU-hours": 256 * 108,
    "kWh 12165.12 / GPU-h = W per GPU": round(12165.12 * 1000 / (256 * 108), 1),
    "tCO2e 3.89 / 12165.12 kWh = kg/kWh": round(3.89 * 1000 / 12165.12, 3),
}
R["fairness_table13"] = {
    "gap male-female (1-click)": round(81.9 - 75.1, 1), "gap (3-click)": round(95.1 - 94.1, 1), "gap (mask)": round(95.9 - 95.2, 1),
    "age 1-click spread (max-min)": round(81.4 - 76.7, 1), "age 3-click spread": round(95.1 - 94.7, 1),
    "note": "표 13 의 EgoExo4D 클립 수, 사람 수는 논문에 없어 검정 불가. 1클릭 6.8점 격차는 논문이 모호성(부분 마스크)으로 설명.",
}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", OUT)
