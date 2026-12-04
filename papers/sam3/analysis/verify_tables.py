"""SAM 3 (arXiv:2511.16719v2) 표 재계산, 지표 검산, 표본 오차 점검. 표준 라이브러리만 쓴다.

실행: python3 analysis/verify_tables.py   -> analysis/verify_tables_results.json
입력 수치는 모두 논문 표(괄호 안 표 번호)에서 옮겼다. 논문에 없는 값은 EXTERNAL 로 표시했다(외부 지식, 미확인).
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("verify_tables_results.json")
R = {}


def r(x, n=2):
    return round(x, n)


# ------------------------------------------------------------------ 1. 지표 정의 검산 (식 1-3, §E.3)
def mcc(tp, tn, fp, fn):
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else 0.0


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


# 장난감: 100개 이미지-NP, 양성 16(논문 Gold 양성 비율 15.6%), 음성 84. 마스크가 맞는 정도는 pmF1 로 따로 준다.
def toy(name, il_tp, il_fn, il_fp, il_tn, pmf1):
    m = mcc(il_tp, il_tn, il_fp, il_fn)
    return {"name": name, "IL_MCC": r(m, 3), "pmF1": pmf1, "cgF1": r(100 * pmf1 * m, 1),
            "image_level_accuracy": r((il_tp + il_tn) / (il_tp + il_fn + il_fp + il_tn), 3)}


R["toy_cgF1"] = [
    toy("A 항상 무언가 예측(음성 84개 모두 오탐)", 16, 0, 84, 0, 0.70),
    toy("B 아무것도 예측 안 함", 0, 16, 0, 84, 0.0),
    toy("C 균형(양성 14/16 맞춤, 오탐 8/84)", 14, 2, 8, 76, 0.70),
    toy("D 보수적(양성 8/16, 오탐 1/84)", 8, 8, 1, 83, 0.70),
    toy("E 완벽한 분류, 마스크는 중간", 16, 0, 0, 84, 0.70),
]
# 분류만 같은 정확도로 보면 B(0.84)가 C(0.90)와 가깝다. MCC 는 B 를 0 으로, A 를 0 으로 만든다.
R["toy_note"] = ("A(항상 예측)와 B(항상 침묵)는 정확도가 16%와 84%로 갈리지만 IL_MCC 는 둘 다 0, cgF1 도 0. "
                 "음성 84%에서 '침묵'이 F1 계열 지표에서 공짜 점수를 받지 못하게 하는 것이 게이트의 역할(§E.3).")

# 식 3 이 표의 행에서도 성립하는가: 평균 행 = 도메인별 cgF1 의 평균, 도메인별 cgF1 ~ 100*IL_MCC*pmF1
t30 = {  # 표 30 (인스턴스 분할, SA-Co/Gold), 도메인 순서: MetaCLIP, SA-1B, Crowded, Food, Sports, Attr, Wiki-Common
    "OWLv2*": dict(avg=24.6, cg=[17.7, 13.3, 15.8, 32.0, 36.0, 35.6, 21.7], mcc=[.52, .50, .51, .65, .64, .63, .54], pm=[34.3, 26.8, 30.7, 49.4, 56.2, 56.2, 40.3]),
    "OWLv2": dict(avg=17.3, cg=[12.2, 9.8, 8.9, 24.4, 24.4, 25.9, 15.4], mcc=[.39, .45, .36, .51, .52, .54, .42], pm=[31.3, 21.7, 24.8, 47.9, 47.0, 48.2, 36.6]),
    "gDino-T": dict(avg=3.3, cg=[2.9, 3.1, .28, .96, 1.1, 13.8, .70], mcc=[.21, .20, .08, .10, .10, .29, .06], pm=[13.9, 15.4, 3.4, 9.8, 11.2, 47.3, 12.1]),
    "LLMDet-L": dict(avg=6.5, cg=[4.5, 5.3, 2.4, 5.5, 4.4, 22.2, 1.2], mcc=[.23, .23, .18, .19, .17, .39, .05], pm=[19.4, 22.8, 13.7, 29.1, 25.3, 57.1, 23.3]),
    "APE-D": dict(avg=16.4, cg=[12.6, 2.2, 7.2, 22.7, 31.8, 26.7, 11.6], mcc=[.42, .22, .35, .51, .56, .47, .29], pm=[30.1, 10.0, 20.3, 45.0, 56.5, 57.3, 39.5]),
    "DINO-X": dict(avg=21.3, cg=[17.2, 19.7, 12.9, 30.1, 28.4, 31.0, 9.7], mcc=[.35, .48, .34, .49, .41, .42, .18], pm=[49.2, 40.9, 37.5, 61.7, 69.4, 74.0, 53.5]),
    "Gemini 2.5": dict(avg=13.0, cg=[9.9, 13.1, 8.2, 19.6, 15.1, 18.8, 6.5], mcc=[.29, .41, .27, .33, .28, .30, .13], pm=[33.8, 32.1, 30.3, 59.5, 53.5, 63.1, 50.3]),
    "SAM 3": dict(avg=54.1, cg=[47.3, 53.7, 61.1, 53.4, 65.5, 54.9, 42.5], mcc=[.81, .86, .90, .79, .89, .76, .70], pm=[58.6, 62.6, 67.7, 67.3, 73.8, 72.0, 60.9]),
    "Human": dict(avg=72.8, cg=[64.1, 64.3, 70.4, 78.3, 80.4, 80.2, 71.6], mcc=[.94, .97, .94, .96, .97, .95, .89], pm=[68.5, 66.6, 75.3, 81.2, 83.1, 84.4, 80.1]),
}
rows = {}
for k, v in t30.items():
    prod = [m * p for m, p in zip(v["mcc"], v["pm"])]
    rows[k] = {"avg_of_domains": r(sum(v["cg"]) / 7, 2), "paper_avg": v["avg"],
               "max_abs_residual_cg_vs_100*MCC*pmF1": r(max(abs(a - b) for a, b in zip(prod, v["cg"])), 2),
               "mean_domain_cgF1_over_human": r(sum(v["cg"]) / 7 / 72.76, 3)}
R["table30_consistency"] = rows

# ------------------------------------------------------------------ 2. AP 대 cgF1: 순위가 바뀌는가 (표 1, 표 33, LVIS 상자)
lvis_box = {"OWLv2": (35.2, 19.9), "OWLv2*": (45.5, 30.2), "gDino-T": (20.5, 15.1), "gDino-B": (25.7, 15.8),
            "LLMDet-L": (42.0, 39.3), "LLMDet-B": (37.8, 36.6), "SAM 3": (53.6, 41.0)}


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: -xs[i])
    rk = [0] * len(xs)
    for pos, i in enumerate(order):
        rk[i] = pos + 1
    return rk


names = list(lvis_box)
ap = [lvis_box[n][0] for n in names]
cg = [lvis_box[n][1] for n in names]
ra, rc = ranks(ap), ranks(cg)
d2 = sum((a - c) ** 2 for a, c in zip(ra, rc))
n = len(names)
R["lvis_box_AP_vs_cgF1"] = {
    "models": names, "AP": ap, "cgF1": cg, "rank_AP": ra, "rank_cgF1": rc,
    "spearman": r(1 - 6 * d2 / (n * (n * n - 1)), 3),
    "rank_flips": [names[i] for i in range(n) if ra[i] != rc[i]],
    "note": "LLMDet-L 은 AP 로 OWLv2* 보다 낮고(42.0 대 45.5) cgF1 로는 높다(39.3 대 30.2). 순위 7개 중 3개(OWLv2*, LLMDet-L, LLMDet-B)가 바뀐다. 상위 1위(SAM 3)는 두 지표에서 같다."}
# SA-Co/Gold 상자 cgF1 (표 33) 과 LVIS 상자 AP 의 관계
gold_box = {"OWLv2": 16.9, "OWLv2*": 24.5, "gDino-B": 6.0, "gDino-T": 3.4, "LLMDet-L": 6.8, "LLMDet-B": 5.0, "SAM 3": 55.7}
gx = [lvis_box[k][0] for k in gold_box]
gy = list(gold_box.values())
rx, ry = ranks(gx), ranks(gy)
d2 = sum((a - c) ** 2 for a, c in zip(rx, ry))
R["lvisAP_vs_goldcgF1"] = {"spearman": r(1 - 6 * d2 / (7 * 48), 3), "rank_LVIS_AP": rx, "rank_Gold_cgF1": ry,
                          "note": "LLMDet-L 은 LVIS AP 3위인데 Gold cgF1 은 4위(6.8), LLMDet-B 는 4위에서 6위(5.0). Gold 는 어휘가 51.8K 라 어휘 확장이 순위를 바꾼다."}

# ------------------------------------------------------------------ 3. "사람 대비 X%" 산술과 프로토콜 (§E.4, 표 1, 5, 29, 39)
R["human_ratio"] = {
    "Gold SAM3/human (54.1/72.8)": r(54.1 / 72.8, 3),
    "Gold box (55.7/74.0)": r(55.7 / 74.0, 3),
    "VEval pHOTA SA-V test (58.0/70.5)": r(58.0 / 70.5, 3),
    "VEval pHOTA YT1B test (69.9/78.4)": r(69.9 / 78.4, 3),
    "VEval pHOTA SmartGlasses test (63.6/72.3)": r(63.6 / 72.3, 3),
    "VEval cgF1 SA-V test (30.3/53.1)": r(30.3 / 53.1, 3),
    "VEval cgF1 YT1B test (50.8/71.2)": r(50.8 / 71.2, 3),
    "VEval cgF1 SmartGlasses test (36.4/58.5)": r(36.4 / 58.5, 3),
}
# 표 29: 3인 주석 부분집합에서 사람 oracle 대 random pair
R["human_protocol_gap"] = {
    "Gold 3-reviewed oracle 76.2 / random-pair 55.5": r(55.5 / 76.2, 3),
    "YT1B test cgF1 85.1 / 75.9": r(75.9 / 85.1, 3),
    "SmartGlasses test cgF1 73.5 / 53.4": r(53.4 / 73.5, 3),
    "SAM3 Gold 54.1 vs 72.8*random-pair-ratio(0.728) 환산(가정: 같은 비율이 전체 사람 수치에 적용)": r(72.8 * 55.5 / 76.2, 1),
    "note": "모델은 3개 정답 중 최선과 비교(oracle), 사람은 최선의 짝 하나를 고른 뒤 한 명을 정답, 한 명을 예측으로 둔다. "
            "무작위 짝으로 재면 사람 점수가 약 27% 낮아진다. 모델의 random-pair 점수는 정답이 3개라 정의되지 않는다(1개만 쓰면 정답이 달라짐).",
}
# 사람 음성 추정: 도메인마다 약 1000개 하위표본 (§E.4)
neg_pairs_gold = 168.9e3 * 0.844
R["human_negative_estimate"] = {"Gold negative image-NP pairs": int(neg_pairs_gold),
                                "human re-annotated (~1000 x 7 domains)": 7000,
                                "fraction": r(7000 / neg_pairs_gold, 4),
                                "note": "IL_MCC 의 음성 칸은 이 4.9% 표본에서 외삽. 'unsure' 선택지를 없애 강제 선택으로 받았다(모델은 기권 없음)."}

# ------------------------------------------------------------------ 4. 벤치마크 규모 (표 24, 25, 28, 서론)
t28 = {"Gold": (51.8e3, 15.8e3, 168.9e3, .844, 126.9e3), "Silver": (54.6e3, 66.1e3, 1.8e6, .940, 219.8e3),
       "Bronze": (105.3e3, 32.5e3, 1.0e6, .849, 261.5e3), "Bio": (166, 5.4e3, 35.9e3, .718, 264.6e3)}
R["benchmark_scale"] = {
    "sum NPs (겹침 포함) vs 논문 '207K unique'": [r(sum(v[0] for v in t28.values()) / 1e3, 1), 207],
    "images sum": r(sum(v[1] for v in t28.values()) / 1e3, 1),
    "image-NP pairs sum (M)": r(sum(v[2] for v in t28.values()) / 1e6, 3),
    "video side: 1.7K videos + 119.8K images": r(119.8 + 1.7, 1),
    "README 문구 '270K unique concepts' vs 논문 207K": "자릿수 뒤바뀜으로 보임(207 vs 270), 표 28 합은 217.1K(겹침 포함)",
    "Gold positive pairs": int(168.9e3 * (1 - .844)),
    "Gold masks per positive pair": r(126.9e3 / (168.9e3 * .156), 2),
    "Gold 평균 이미지당 NP": r(168.9e3 / 15.8e3, 2),
    "Gold 0-shot NP 비율(%)": 6.98,
    "Gold 학습에서 본 NP 비율(%)": r(100 - 6.98, 2),
}
# 학습 데이터 통계 자기 일관성: masks per pair = NP-mask / (img-NP * (1 - neg))
R["train_stats_consistency"] = {
    "SA-Co/HQ 52.3M/(146.1M*0.115) vs 표 3.10": r(52.3e6 / (146.1e6 * 0.115), 2),
    "SA-Co/SYN 1.4B/(1.7B*0.26) vs 표 3.17": r(1.4e9 / (1.7e9 * 0.26), 2),
    "SA-Co/EXT 70.5M/(136.6M*0.282) vs 표 1.83": r(70.5e6 / (136.6e6 * 0.282), 2),
    "SA-Co/VIDEO 467.1K/(134.3K*0.733) vs 표 4.75": r(467.1e3 / (134.3e3 * 0.733), 2),
    "HQ images 1.2+2.4+1.6 vs 5.2M": r(1.2 + 2.4 + 1.6, 1),
    "HQ img-NP 4.3+122.2+19.5 vs 146.1M": r(4.3 + 122.2 + 19.5, 1),
    "video 평균 84.1 프레임 @6 fps = 초": r(84.1 / 6, 1),
    "HQ unique NP 4.0M, img-NP 146.1M -> NP당 이미지": r(146.1e6 / 4.0e6, 1),
}

# ------------------------------------------------------------------ 5. 데이터 엔진 처리량 (표 15, 16, §4, §A.4)
t15 = {"human_NP": (236, 71), "human_masks": (205, 70), "engine_allhuman": (207, 30), "engine_full": (152, 6)}  # (양성, 음성) 초
neg_share = 0.885
datamix = {k: r(neg_share * v[1] + (1 - neg_share) * v[0], 1) for k, v in t15.items()}
R["table15_datamix_recompute"] = {"recomputed": datamix, "paper": {"human_NP": 90, "human_masks": 86, "engine_allhuman": 50, "engine_full": 23}}
R["table15_speedups"] = {
    "engine_allhuman -> full (AI verifier 효과, 논문 '2배')": r(datamix["engine_allhuman"] / datamix["engine_full"], 2),
    "human_NP -> full (엔진 전체 효과)": r(datamix["human_NP"] / datamix["engine_full"], 2),
    "음성만 (30/6, 논문 5x)": r(30 / 6, 2),
    "양성만 (207/152, 논문 36%)": r(207 / 152, 3),
    "human_masks -> engine_full": r(datamix["human_masks"] / datamix["engine_full"], 2),
}
sens = {}
for p in (0.0, 0.25, 0.5, 0.75, 0.885, 0.95):
    a = p * 30 + (1 - p) * 207
    b = p * 6 + (1 - p) * 152
    sens[str(p)] = r(a / b, 2)
R["ai_verifier_speedup_vs_negative_share"] = sens
R["table16_video"] = {"engine_allhuman / human_NP 시간": r(3221 / 2307, 3), "masklet 비 (1860/1700)": r(1860 / 1700, 3),
                      "마스크릿당 시간 human_NP": r(2307 / 2.52, 0), "마스크릿당 시간 engine": r(3221 / 2.76, 0),
                      "note": "영상은 엔진이 40% 느리다. 처리량 향상 주장은 이미지 음성 문구 중심."}

# ------------------------------------------------------------------ 6. AI 검증자 정확도 (표 23)
mv_h = [72.3, 72.9, 76.8, 79.2, 72.4, 72.3, 79.0]
mv_a = [77.1, 74.6, 79.4, 80.1, 75.3, 75.9, 81.3]
ev_h = [81.2, 82.4, 76.7, 87.3, 79.5, 73.8, 91.5]
ev_a = [82.6, 81.3, 75.1, 84.7, 78.8, 76.8, 88.4]
mean = lambda x: sum(x) / len(x)
sens_n = {}
for npd in (300, 1000, 3000):  # 도메인당 평가 항목 수 가정 (논문에 없음)
    out = {}
    for tag, h, a in (("MV", mv_h, mv_a), ("EV", ev_h, ev_a)):
        d = mean(a) - mean(h)
        # 비짝지음 이항 SE(보수적). 같은 항목을 둘이 풀었으므로 짝지음이면 더 작다.
        se = math.sqrt(sum((x / 100) * (1 - x / 100) / npd for x in h) / 49 + sum((x / 100) * (1 - x / 100) / npd for x in a) / 49) * 100
        out[tag] = {"diff_pp(AI-human)": r(d, 2), "se_pp": r(se, 2), "z": r(d / se, 2)}
    sens_n[f"n_per_domain={npd}"] = out
R["table23_verifier"] = {
    "MV human mean": r(mean(mv_h), 2), "MV AI mean": r(mean(mv_a), 2), "EV human mean": r(mean(ev_h), 2), "EV AI mean": r(mean(ev_a), 2),
    "domains where AI < human (MV)": sum(a < h for a, h in zip(mv_a, mv_h)),
    "domains where AI < human (EV)": sum(a < h for a, h in zip(ev_a, ev_h)),
    "MV error rate AI (%)": r(100 - mean(mv_a), 1), "EV error rate AI (%)": r(100 - mean(ev_a), 1),
    "sensitivity(가정 n)": sens_n,
    "note": "평가 항목 수가 논문에 없다. '사람' 정확도는 한 사람을 나머지 사람들의 다수결과 비교한 값(leave-one-out)이라 "
            "사람 쪽에는 정답 잡음이 더 들어간다(나머지 2명이면 다수결 동률 처리가 필요). AI 정확도 77.7(MV)과 81.1(EV)은 "
            "5지·6지 선택형 정확도라 오류율이 22.3%와 18.9%다.",
}
# 검증자 오수락이 데이터로 새는 양: 가정 기반 계산(모델 가정, 논문 수치 아님)
leak = {}
for acc_neg_fp in (0.02, 0.05, 0.10):
    leak[str(acc_neg_fp)] = {"SYN 양성+음성 1.7B 쌍 중 오수락 쌍 수(M)": r(1.7e9 * acc_neg_fp / 1e6, 0)}
R["leak_assumption_only"] = {"assumption": "AI 검증자의 오수락률 e 가 SA-Co/SYN 1.7B 이미지-NP 쌍에 독립으로 적용된다고 가정(논문에 e 없음)", "e -> 오수락 쌍(M)": leak,
                            "paper_signal": "SYN 학습 후 Gold cgF1: 교사(SAM3+AI검증자) 55.4 대 SYN만으로 학습한 학생 32.8(+EXT, 표 13). 교사가 학생보다 22.6 높다."}

# ------------------------------------------------------------------ 7. 소거(표 9, 10) 산술
R["table9_arith"] = {
    "9a presence 50.7->52.2": r(52.2 - 50.7, 1), "9a IL_MCC 0.77->0.82": r(.82 - .77, 2),
    "9b #neg 0->30 cgF1": r(43.0 - 28.3, 1), "9b IL_MCC": r(.68 - .44, 2),
    "9c SYN over EXT (본문 +8.8, 표 32.8-23.7)": r(32.8 - 23.7, 1),
    "9c HQ on top (본문 +14.6, 표 47.4-32.8)": r(47.4 - 32.8, 1),
    "9d EV AI +7.2": r(61.2 - 54.0, 1), "9d MV AI +1.1": r(62.3 - 61.2, 1),
    "9d 격차 닫힘 비율 (62.3-54.0)/(72.8-54.0)": r((62.3 - 54.0) / (72.8 - 54.0), 3),
    "9a cgF1 ~ 100*MCC*pmF1 (0.77*65.4, 0.82*63.4)": [r(77 * .654, 1), r(82 * .634, 1)],
}

# ------------------------------------------------------------------ 8. 영상 VOS 표 6 (표본 오차: 영상 수 x 가정 sigma_d)
t6 = {  # (SAM 3, SAM 2.1 L, 영상 수, 출처)
    "MOSEv1 val": (78.4, 77.9, 311, "EXTERNAL(MOSE 논문)"),
    "DAVIS17 val": (92.2, 90.7, 30, "EXTERNAL(DAVIS 2017)"),
    "LVOSv2 val": (88.5, 79.6, 136, "SAM 2 논문 표 16"),
    "SA-V val": (83.5, 77.9, 155, "SAM 2 논문 §5.2"),
    "SA-V test": (84.4, 78.4, 150, "SAM 2 논문 §5.2"),
    "YTVOS19 val": (89.7, 89.3, 507, "EXTERNAL(YouTube-VOS 2019)"),
}
res6 = {}
for k, (a, b, nv, src) in t6.items():
    d = a - b
    row = {"gap": r(d, 1), "n_videos": nv, "src": src}
    for sd in (8, 12, 20):
        se = sd / math.sqrt(nv)
        row[f"z@sigma_d={sd}"] = r(d / se, 2)
    res6[k] = row
R["table6_vos_vs_sam21"] = res6
R["table6_notes"] = ("MOSEv2 val +12.4(60.3 대 47.9)는 SAM 2.1 쪽이 제로샷(†)이고 SAM 3 학습 데이터에는 MOSEv2 가 들어 있다"
                    "(표 26 SA-Co/VIDEO-EXT: DAVIS2017, MOSEv2, YTVOS2019). 같은 조건 비교가 아니다. "
                    "DAVIS17, MOSEv1, YTVOS19 도 VIDEO-EXT 에 학습 분할이 들어간다.")
# 표 7 (SA-37 대화형 이미지), 그림 21 평균 재계산
t7 = {"SAM 1 H": (58.5, 77.0, 82.1, 41.0), "SAM 2.1 L": (66.4, 80.3, 84.3, 93.0), "SAM 3": (66.1, 81.3, 85.1, 43.5)}
R["table7_sa37"] = {"1-click SAM3-SAM2.1": r(66.1 - 66.4, 1), "3-click": r(81.3 - 80.3, 1), "5-click": r(85.1 - 84.3, 1),
                    "FPS ratio SAM2.1/SAM3": r(93.0 / 43.5, 2),
                    "note": "§F.6 은 '1 또는 5클릭에서 더 정확'이라 쓰지만 1클릭은 -0.3이다. 속도는 2.1배 느리다."}
off3 = [79.1, 91.0, 89.7, 88.8, 68.9, 77.6, 85.9, 75.6, 71.6]
off2 = [77.0, 90.2, 87.9, 90.3, 68.5, 79.2, 88.3, 74.1, 67.5]
on3 = [79.2, 89.6, 89.7, 87.9, 73.1, 77.5, 84.2, 75.6, 67.9]
on2 = [77.5, 88.9, 87.8, 88.7, 72.7, 78.6, 85.5, 74.0, 65.0]
dd = [a - b for a, b in zip(off3, off2)]
sdd = math.sqrt(sum((x - mean(dd)) ** 2 for x in dd) / 8)
R["fig21_interactive_video"] = {
    "offline mean SAM3 / SAM2": [r(mean(off3), 2), r(mean(off2), 2)], "paper": [80.9, 80.3],
    "online mean SAM3 / SAM2": [r(mean(on3), 2), r(mean(on2), 2)], "paper_online": [80.5, 79.8],
    "offline datasets SAM3 < SAM2": sum(a < b for a, b in zip(off3, off2)),
    "offline paired t over 9 datasets": r(mean(dd) / (sdd / 3), 2),
    "note": "데이터셋 9개 기준 대응 t. 평균 차 +0.6, 3개 데이터셋(LV-VIS, UVO, VIPSeg)에서 SAM 3 이 더 낮다.",
}

# ------------------------------------------------------------------ 9. 도메인 부호 검정과 카운팅 표본 오차
best_base = {}
dom = ["MetaCLIP", "SA-1B", "Crowded", "Food", "Sports", "Attr", "Wiki-Common"]
for i, d in enumerate(dom):
    best = max((v["cg"][i], k) for k, v in t30.items() if k not in ("SAM 3", "Human"))
    best_base[d] = {"best_baseline": best[1], "cgF1": best[0], "SAM3": t30["SAM 3"]["cg"][i], "gap": r(t30["SAM 3"]["cg"][i] - best[0], 1)}
R["gold_domain_best_baseline"] = best_base
R["gold_domain_sign_test"] = {"SAM3 > best baseline in": f"{sum(v['gap'] > 0 for v in best_base.values())}/7", "two_sided_p": r(2 * 0.5 ** 7, 4),
                              "min_gap": min(v["gap"] for v in best_base.values())}


def two_prop(p1, n1, p2, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"diff_pp": r((p1 - p2) * 100, 2), "se_pp": r(se * 100, 2), "z": r((p1 - p2) / se, 2)}


R["counting_se"] = {
    "CountBench n=487: SAM3 93.8 vs Molmo-72B 92.4": two_prop(.938, 487, .924, 487),
    "CountBench SAM3 vs Gemini 2.5 Pro 92.4": two_prop(.938, 487, .924, 487),
    "PixMo n=529: SAM3 86.2 vs Molmo-72B 88.8": two_prop(.862, 529, .888, 529),
    "PixMo SAM3 vs DINO-X 85.0": two_prop(.862, 529, .850, 529),
    "Tab 4 vs Tab 38(내부 체크포인트 IoM, 무presence)": {"CountBench acc": [93.8, 94.0], "MAE": [0.12, 0.11], "PixMo acc": [86.2, 86.3]},
    "note": "경쟁 수치는 '이전 기술 보고서'에서 가져온 값이라 표본(링크 소실 후 487/529 대 원래 540)이 다를 수 있다. 비짝지음 근사.",
}

# ------------------------------------------------------------------ 10. 영상 PCS 배수와 Multiplex
R["video_pcs"] = {
    "SA-V test cgF1 SAM3 / T-by-D (같은 검출기)": r(30.3 / 25.7, 2),
    "SA-V test cgF1 SAM3 / LLMDet+SAM3 tracker": r(30.3 / 2.3, 1),
    "YTVIS21 SAM3 57.4 vs GLEE(all NPs) 62.2": r(57.4 - 62.2, 1),
    "LVVIS SAM3 36.3 / GLEE 20.8": r(36.3 / 20.8, 2),
    "OVIS 60.5 / GLEE 38.7": r(60.5 / 38.7, 2),
    "temporal disambiguation 효과 pHOTA SA-V test": r(58.0 - 55.9, 1),
    "cgF1 SA-V test": r(30.3 - 27.1, 1),
    "VL_MCC 상승(꺼짐 0.63 -> 켜짐 0.69, SA-V test)": [0.63, 0.69],
    "note": "'기존 시스템의 2배'는 GLEE 와 LLMDet 등 SA-Co 로 학습하지 않은 기준선(cgF1 0.1~2.3) 대비 효과가 크다. "
            "같은 검출기를 쓰는 T-by-D 대비는 1.18배다.",
}
R["multiplex"] = {"FPS 11.5 vs 2.2 @128 obj": r(11.5 / 2.2, 2), "README '~7x' vs 논문 5.2x": "다른 구현·기준(README는 11월 릴리스 대비, 논문 그림 30은 최적화 내부 구현끼리)",
                  "Tab43 YT1B cgF1 +2.7 (Multiplex) / +2.1 (3.1)": [r(53.5 - 50.8, 1), r(52.9 - 50.8, 1)]}
R["params"] = {"vision+text+det/trk (M)": 450 + 300 + 100, "README": 848}
R["table4_vs_38_note"] = "표 4(SAM 3 0.12/93.8)와 표 38 내부 체크포인트(0.11/94.0)가 달라 같은 체크포인트인지 불분명."

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
