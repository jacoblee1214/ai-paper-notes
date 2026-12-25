"""Honeybee(arXiv:2312.06742 v2) 인쇄된 표 재계산. 모델 추론, 학습, 몬테카를로 없음(닫힌 식과 산술만).

실행(저장소 루트):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I honeybee/analysis/recompute.py
결과는 같은 폴더의 recompute_results.json 에 쓴다. 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓸 것.

절 구성
  S1 표 내부 정합(AvgN, 표 14 합계, 표 1 차이, 표 6/7 중복)
  S2 표 3의 소표본 복원(정수 개수, 문항 수 추정)
  S3 표 3 쌍 비교의 표준오차와 z(독립 이항 상한, 짝지음 최선 하한)
  S4 표 8/9/5/10 쌍 비교(AvgN의 표준오차)
  S5 표 4(데이터 절제)의 화살표 기준과 표본 오차
  S6 단계 시간 대 토큰 수(표 8)와 파라미터·FLOPs 산술
  S7 학습 자료량 산술(표 11, 표 6의 기준선과 비교)
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def r1(x):
    return round(float(x), 2)


# ---------------------------------------------------------------------------
# S1. 표 내부 정합
# ---------------------------------------------------------------------------
# 표 3: (M, s/step, MME_POS, MMB_SR, MMB_OL, MMB_PR, SEED_SR, SEED_IL, AvgN)
T3 = {
    "B2 Resampler 144": (144, 2.28, 75.0, 22.2, 43.2, 62.5, 47.5, 50.6, 43.9),
    "B3 C-Abs 144": (144, 2.23, 135.0, 24.4, 54.3, 66.7, 49.0, 58.8, 53.5),
    "B4 Linear 256": (256, 3.04, 140.0, 24.4, 40.7, 70.8, 48.9, 60.9, 52.6),
    "B5 Resampler 256": (256, 3.12, 73.3, 24.4, 37.0, 79.2, 44.4, 51.8, 45.6),
    "B6 C-Abs 256": (256, 3.07, 136.7, 26.7, 55.6, 75.0, 52.7, 59.3, 56.3),
}


def avgn3(row):
    pos, sr, ol, pr, ssr, sil = row[2:8]
    return (pos / 2 + sr + ol + pr + ssr + sil) / 6  # MME POS 상한 200 -> 100 환산


s1 = {"table3_avgn": {}}
for k, v in T3.items():
    s1["table3_avgn"][k] = {"printed": v[8], "recomputed": r1(avgn3(v)), "diff": r1(avgn3(v) - v[8])}

# 표 8 (M별 projector): MMB, SEED_I, MMEP, AvgN, s/step
T8 = {
    ("Linear", 256): (3.04, 67.1, 65.1, 1556.5, 70.0),
    ("Resampler", 64): (1.69, 65.9, 58.9, 1394.7, 64.8),
    ("Resampler", 144): (2.28, 66.0, 57.0, 1389.6, 64.2),
    ("Resampler", 256): (3.12, 67.1, 59.9, 1489.6, 67.2),
    ("Resampler", 400): (4.27, 67.7, 61.5, 1502.5, 68.1),
    ("C-Abs", 64): (1.65, 69.2, 62.9, 1528.1, 69.5),
    ("C-Abs", 144): (2.23, 69.2, 64.2, 1568.2, 70.6),
    ("C-Abs", 256): (3.07, 70.2, 65.3, 1586.8, 71.6),
    ("C-Abs", 400): (4.15, 70.8, 65.5, 1615.0, 72.3),
}
# 표 9 (구조 절제)
T9 = {
    "Linear": (67.1, 65.1, 1556.5, 70.0),
    "2-layer MLP": (68.3, 64.5, 1557.2, 70.2),
    "6-layer MLP": (68.5, 63.5, 1509.2, 69.1),
    "Resampler": (66.0, 57.0, 1389.6, 64.2),
    "Resampler w/ pos-emb": (65.9, 58.0, 1384.7, 64.4),
    "ResNet (C-Abs)": (69.2, 64.2, 1568.2, 70.6),
    "ConvNext": (66.2, 61.9, 1525.4, 68.1),
    "StandardConv": (67.4, 57.1, 1409.7, 65.0),
    "Deformable (D-Abs)": (68.6, 63.2, 1548.3, 69.7),
    "Deformable w/o v-pooled Q": (68.4, 63.1, 1521.7, 69.2),
    "Deformable w/o M-RP": (68.5, 62.9, 1497.0, 68.7),
}
# 표 5 (MMB, SEED_I, MMEP, AvgN)
T5 = {
    "5a per-dataset": (68.7, 64.1, 1543.2, 70.0),
    "5a per-task": (65.7, 62.1, 1488.9, 67.4),
    "5a per-sample-100k": (63.6, 62.8, 1494.8, 67.1),
    "5a per-dataset-tuned": (69.2, 64.2, 1568.2, 70.6),
    "5b multi dataset name": (66.8, 64.2, 1483.1, 68.4),
    "5b multi task name": (68.4, 64.1, 1507.5, 69.3),
    "5c coarse single": (68.9, 64.0, 1553.8, 70.2),
    "5c fine multi": (68.1, 64.2, 1581.2, 70.5),
    "5c fine multi+flip": (67.4, 63.3, 1575.9, 69.8),
    "5d no MT": (69.1, 63.5, 1518.2, 69.5),
    "5d MT only": (67.8, 63.7, 1546.1, 69.6),
}
# 표 10 (MMB, SEED_I, MMEP, MME, AvgN, LLaVAW)
T10 = {
    "default": (69.2, 64.2, 1568.2, 1860.7, 70.6, 64.5),
    "(i) image indicator": (67.4, 62.5, 1543.4, 1809.5, 69.0, 60.5),
    "(ii) last layer": (69.2, 63.7, 1566.1, 1839.3, 70.4, 62.1),
    "(iii) LLaMA-2-chat": (70.0, 63.6, 1551.7, 1822.0, 70.4, 62.8),
    "(iv) LoRA r64": (35.0, 48.9, 1016.1, 1156.1, 44.9, 59.2),
    "(iv) LoRA r256": (47.3, 49.9, 959.1, 1217.3, 48.4, 64.0),
    "(v) pretrain 200k": (69.1, 63.8, 1586.6, 1855.2, 70.7, 66.4),
    "(vi) inst 10k": (69.3, 64.3, 1586.8, 1868.6, 71.0, 66.6),
    "(vi) inst 16k": (70.9, 63.8, 1550.6, 1856.7, 70.7, 66.0),
}


def avgn3b(mmb, seed, mmep):
    return (mmb + seed + mmep / 20) / 3


chk = {}
for name, d in {
    "T8": {f"{k[0]} {k[1]}": (v[1], v[2], v[3], v[4]) for k, v in T8.items()},
    "T9": T9,
    "T5": T5,
    "T10": {k: (v[0], v[1], v[2], v[4]) for k, v in T10.items()},
}.items():
    bad = []
    mx = 0.0
    for k, v in d.items():
        calc = avgn3b(v[0], v[1], v[2])
        diff = calc - v[3]
        mx = max(mx, abs(diff))
        if abs(diff) > 0.06:
            bad.append((k, v[3], r1(calc)))
    chk[name] = {"rows": len(d), "max_abs_diff": r1(mx), "mismatch_over_0.06": bad}
s1["avgn_tables"] = chk

# 표 14a: MME 세부(최종 4모델)
mme_sub = ["existence", "count", "position", "color", "poster", "celebrity", "scene", "landmark", "artwork", "OCR"]
T14A = {
    "C-7B": ([185.0, 145.0, 161.7, 180.0, 166.7, 152.4, 157.3, 174.5, 129.3, 132.5], 1584.2, [112.1, 37.5, 100.0, 57.5], 307.1, 1891.3),
    "D-7B": ([175.0, 153.3, 143.3, 175.0, 155.4, 148.2, 153.3, 163.3, 129.8, 147.5], 1544.1, [111.4, 47.5, 72.5, 60.0], 291.4, 1835.5),
    "C-13B": ([185.0, 141.7, 173.3, 170.0, 178.2, 172.4, 160.3, 173.5, 142.5, 132.5], 1629.3, [127.1, 47.5, 80.0, 60.0], 314.6, 1944.0),
    "D-13B": ([195.0, 175.0, 146.7, 168.3, 168.0, 164.7, 156.5, 174.5, 131.0, 152.5], 1632.2, [130.0, 62.5, 82.5, 42.5], 317.5, 1949.7),
}
s1["table14a"] = {}
for k, (sub, psum, cog, csum, tot) in T14A.items():
    s1["table14a"][k] = {
        "perception_sum": r1(sum(sub)),
        "perception_printed": psum,
        "cognition_sum": r1(sum(cog)),
        "cognition_printed": csum,
        "total_recomputed": r1(sum(sub) + sum(cog)),
        "total_printed": tot,
    }

# 표 14b: SEED-Bench(이미지) 차원별 정확도. 문항 수 n 은 SEED-Bench 공개 통계(이 세션에서 논문 텍스트로는 확인 못 함)
SEED_N = {
    "scene": 3158, "identity": 1831, "attributes": 4649, "location": 978, "counting": 2447,
    "spatial": 657, "interaction": 97, "visual_reasoning": 331, "text": 85,
}
T14B = {
    "C-7B": ([73.4, 67.8, 64.6, 59.8, 55.6, 48.4, 73.2, 74.9, 41.2], 64.5),
    "D-7B": ([73.1, 67.9, 62.3, 60.8, 55.0, 49.8, 67.0, 73.1, 27.1], 63.5),
    "C-13B": ([75.4, 74.0, 68.1, 65.5, 59.2, 54.2, 71.1, 79.5, 38.8], 68.2),
    "D-13B": ([74.8, 71.2, 65.4, 64.6, 59.3, 51.6, 69.1, 78.5, 24.7], 66.6),
}
# 순서: Scene, Instance identity, attributes, location, counting, spatial relation, interaction, visual reasoning, text
order = ["scene", "identity", "attributes", "location", "counting", "spatial", "interaction", "visual_reasoning", "text"]
ns = np.array([SEED_N[o] for o in order], float)
s1["seed_n_total"] = int(ns.sum())
s1["table14b_weighted"] = {}
for k, (v, tot) in T14B.items():
    w = float((ns * np.array(v)).sum() / ns.sum())
    s1["table14b_weighted"][k] = {"printed_total": tot, "weighted_by_n": r1(w), "diff": r1(w - tot)}


# 소표본 차원에서 인쇄값이 k/n 으로 표현되는지(정수 개수 복원)
def grim_ok(pct, n, dec=1):
    ks = [int(round(pct * n / 100)) + d for d in (-1, 0, 1)]
    return any(round(100 * k / n, dec) == round(pct, dec) for k in ks if 0 <= k <= n)


grim = {}
for dim in ["interaction", "text", "visual_reasoning"]:
    i = order.index(dim)
    vals = [T14B[m][0][i] for m in T14B]
    grim[dim] = {"n": SEED_N[dim], "values": vals, "all_representable": all(grim_ok(x, SEED_N[dim]) for x in vals)}
# 우연히 표현될 확률 ~ 0.1/ (100/n) 이므로 n=97, 85 에서 4값 모두 통과하면 n 가정을 지지
s1["seed_grim"] = grim

# 표 14d: LLaVA-Bench 하위 점수와 전체의 가중치(최소제곱). 알려진 문항 구성은 복잡 추론 28, 대화 17, 상세 15
T14D = {"C-7B": (84.6, 50.3, 55.1, 67.1), "D-7B": (79.6, 49.4, 62.6, 66.3), "C-13B": (82.5, 72.9, 66.7, 75.7), "D-13B": (84.1, 68.6, 57.8, 72.9)}
A = np.array([[v[0], v[1], v[2]] for v in T14D.values()])
b = np.array([v[3] for v in T14D.values()])
w, *_ = np.linalg.lstsq(A, b, rcond=None)
known = np.array([28, 17, 15]) / 60
s1["table14d_weights_lstsq"] = {"complex_conv_detail": [r1(x) for x in w], "sum": r1(w.sum()), "known_28_17_15_over_60": [r1(x) for x in known],
                                  "pred_with_known": [r1(float(A[i] @ known)) for i in range(4)], "printed": b.tolist()}

# 표 1(초록): 차이 산술
T1 = {"MMB": (67.7, 73.6, 5.9), "SEED_I": (68.1, 68.6, 0.5), "MMEP": (1531, 1661, 130), "MME": (1848, 1977, 129), "LLaVAW": (70.7, 77.5, 6.8)}
s1["table1_deltas"] = {k: {"recomputed": r1(v[1] - v[0]), "printed": v[2]} for k, v in T1.items()}
# 표 1의 Honeybee 값 = 표 7 마지막 행(13B, 336, M=576). 표 6의 최종 설정(7B M=144, 13B M=256)이 아니다
s1["table1_source_row"] = "Table 7: 13B, 336px, M=576 (MMB 73.6, MMEP 1661.1, MME 1976.5, SEED 68.6, LLaVAW 77.5)"
R["S1"] = s1

# ---------------------------------------------------------------------------
# S2. 표 3 소표본 복원: 문항 수 n 을 인쇄값의 이산 간격으로 추정
# ---------------------------------------------------------------------------
cols = {"MMB_SR": [r[3] for r in T3.values()], "MMB_OL": [r[4] for r in T3.values()], "MMB_PR": [r[5] for r in T3.values()],
        "SEED_SR": [r[6] for r in T3.values()], "SEED_IL": [r[7] for r in T3.values()]}
# 보강: 표 14의 같은 차원 값
cols["SEED_SR"] += [T14B[m][0][5] for m in T14B]
cols["SEED_IL"] += [T14B[m][0][3] for m in T14B]


def consistent_n(vals, nmax, nmin=5):
    return [n for n in range(nmin, nmax + 1) if all(grim_ok(v, n) for v in vals)]


s2 = {}
for c in ["MMB_SR", "MMB_OL", "MMB_PR"]:
    ns_ok = consistent_n(cols[c], 400)
    s2[c] = {"values": cols[c], "smallest_consistent_n": ns_ok[:6]}
s2["SEED_SR_657_consistent"] = all(grim_ok(v, 657) for v in cols["SEED_SR"])
s2["SEED_IL_978_consistent"] = all(grim_ok(v, 978) for v in cols["SEED_IL"])
# MME 하위 과제: 이미지 30장, 질문 60개(논문이 아니라 MME 논문 §2.2: 4개 과제 각 30 이미지 60 쌍)
s2["MME_POS_images"] = 30
pos_vals = [r[2] for r in T3.values()]
# 점수 = 100*(acc + acc+), acc 간격 1/60, acc+ 간격 1/30 -> 점수 간격 1.667
s2["MME_POS_multiple_of_1.667"] = [abs(v / (100 / 60) - round(v / (100 / 60))) < 0.03 for v in pos_vals]
s2["MME_perception_images_total"] = 30 * 4 + 147 + 170 + 200 + 200 + 200 + 20  # OCR 20 images(40 pairs)
s2["MME_perception_questions_total"] = 2 * s2["MME_perception_images_total"]
R["S2"] = s2

# 문항 수(가정 포함)
N = {"MMB_SR": 45, "MMB_OL": 81, "MMB_PR": 24, "SEED_SR": 657, "SEED_IL": 978, "MME_POS_img": 30}


def mme_sub_se(score, n_img):
    """MME 하위 과제 점수(0-200)의 표준오차. 이미지당 두 질문이 독립이라는 가정.
    점수 = 이미지 평균(50*c + 100*[c==2]); 질문 정확도 p 는 p + p^2 = score/100 에서."""
    s = max(min(score, 199.99), 0.01)
    p = (-1 + math.sqrt(1 + 4 * s / 100)) / 2
    p2, p1 = p * p, 2 * p * (1 - p)
    mean = 50 * p1 + 200 * p2
    ex2 = 2500 * p1 + 40000 * p2
    return math.sqrt((ex2 - mean * mean) / n_img)


def binom_se(pct, n):
    p = pct / 100
    return 100 * math.sqrt(p * (1 - p) / n)


# ---------------------------------------------------------------------------
# S3. 표 3 쌍 비교: AvgN 차이의 SE
# ---------------------------------------------------------------------------
keys3 = list(T3.keys())


def avgn3_se_unpaired(row):
    """한 모델 AvgN 의 SE(독립 이항 가정). 단위: AvgN 점"""
    pos = row[2]
    v = [
        (mme_sub_se(pos, N["MME_POS_img"]) / 2) ** 2,  # /200*100
        binom_se(row[3], N["MMB_SR"]) ** 2,
        binom_se(row[4], N["MMB_OL"]) ** 2,
        binom_se(row[5], N["MMB_PR"]) ** 2,
        binom_se(row[6], N["SEED_SR"]) ** 2,
        binom_se(row[7], N["SEED_IL"]) ** 2,
    ]
    return math.sqrt(sum(v)) / 6


def avgn3_se_paired_best(a, b):
    """같은 문항에서 차이만 나는 최선의 경우(갈림 문항이 순증가분뿐)의 SE 하한. 단위: AvgN 점.
    부분 과제 i: 순증가 개수 dk_i, 변수 d_i in {0,+1}(MME 는 걸음 0.25*200 환산) -> var = dk/n^2 (퍼센트^2)."""
    v = []
    # MMB, SEED
    for idx, key in [(3, "MMB_SR"), (4, "MMB_OL"), (5, "MMB_PR"), (6, "SEED_SR"), (7, "SEED_IL")]:
        n = N[key]
        dk = abs(round((a[idx] - b[idx]) * n / 100))
        v.append(100 ** 2 * dk / n ** 2)
    # MME POS: 이미지 30, 최소 걸음 50/200 = 25% 환산
    d = abs(a[2] - b[2]) / 2  # AvgN 환산 점수
    n = N["MME_POS_img"]
    step = 25.0
    m = d / step * n / n  # 걸음 개수/n 의 비율 아님: d = step*m/n  -> m = d*n/step
    m = d * n / step
    v.append(step ** 2 * m / n ** 2)
    return math.sqrt(sum(v)) / 6


pairs3 = [("B3 C-Abs 144", "B2 Resampler 144"), ("B6 C-Abs 256", "B5 Resampler 256"), ("B3 C-Abs 144", "B4 Linear 256"),
          ("B6 C-Abs 256", "B4 Linear 256"), ("B4 Linear 256", "B5 Resampler 256"), ("B4 Linear 256", "B2 Resampler 144")]
s3 = {"pairs": [], "note": "SE_unpaired = 독립 이항 상한(짝지음을 무시), SE_best = 갈림 문항이 순증가분뿐인 하한. 학습 시드 변동은 어느 쪽에도 없음"}
for a, b in pairs3:
    ra, rb = T3[a], T3[b]
    diff = avgn3(ra) - avgn3(rb)
    se_u = math.sqrt(avgn3_se_unpaired(ra) ** 2 + avgn3_se_unpaired(rb) ** 2)
    se_b = avgn3_se_paired_best(ra, rb)
    s3["pairs"].append({"A": a, "B": b, "dAvgN": r1(diff), "SE_unpaired": r1(se_u), "z_unpaired": r1(diff / se_u),
                        "SE_best": r1(se_b), "z_best": r1(diff / se_b) if se_b > 0 else None})
# 하위 과제별 순증가 문항 수
dk = []
for a, b in [("B3 C-Abs 144", "B2 Resampler 144"), ("B3 C-Abs 144", "B4 Linear 256"), ("B6 C-Abs 256", "B4 Linear 256")]:
    row = {"A": a, "B": b}
    for idx, key in [(3, "MMB_SR"), (4, "MMB_OL"), (5, "MMB_PR"), (6, "SEED_SR"), (7, "SEED_IL")]:
        row[key] = {"net_items": round((T3[a][idx] - T3[b][idx]) * N[key] / 100), "n": N[key]}
    row["MME_POS"] = {"score_diff": r1(T3[a][2] - T3[b][2]), "SE_of_diff_unpaired": r1(math.sqrt(mme_sub_se(T3[a][2], 30) ** 2 + mme_sub_se(T3[b][2], 30) ** 2))}
    dk.append(row)
s3["net_items"] = dk
# 표 3에서 MME POS 가 AvgN 차이에 기여하는 몫
s3["pos_share"] = {
    "B3-B2": {"dAvgN": r1(avgn3(T3["B3 C-Abs 144"]) - avgn3(T3["B2 Resampler 144"])), "from_MME_POS": r1((135.0 - 75.0) / 2 / 6)},
    "B3-B4": {"dAvgN": r1(avgn3(T3["B3 C-Abs 144"]) - avgn3(T3["B4 Linear 256"])), "from_MME_POS": r1((135.0 - 140.0) / 2 / 6)},
}
R["S3"] = s3

# ---------------------------------------------------------------------------
# S4. 표 8/9/5/10 쌍 비교(AvgN SE)
# ---------------------------------------------------------------------------
IMG = [30, 30, 30, 30, 147, 170, 200, 200, 200, 20]
PROFILE = np.array(T14A["C-7B"][0])  # C-7B 의 하위 과제 모양을 비례 배분에 사용


def mmep_se(mmep):
    scale = mmep / PROFILE.sum()
    subs = np.minimum(PROFILE * scale, 199.9)
    return math.sqrt(sum(mme_sub_se(s, n) ** 2 for s, n in zip(subs, IMG)))


N_MMB_ASSUME = 1164  # MMBench dev 질문 수(공개 통계, 논문 텍스트로 미확인). 민감도는 아래 sens 에서
N_SEED_I = int(ns.sum())  # 14233


def avgn_se(mmb, seed, mmep, n_mmb=N_MMB_ASSUME):
    return math.sqrt(binom_se(mmb, n_mmb) ** 2 + binom_se(seed, N_SEED_I) ** 2 + (mmep_se(mmep) / 20) ** 2) / 3


def diff_row(name_a, a, name_b, b, n_mmb=N_MMB_ASSUME):
    # a, b = (mmb, seed, mmep)
    d = avgn3b(*a) - avgn3b(*b)
    se = math.sqrt(avgn_se(*a, n_mmb=n_mmb) ** 2 + avgn_se(*b, n_mmb=n_mmb) ** 2)
    return {"A": name_a, "B": name_b, "dAvgN": r1(d), "SE_unpaired": r1(se), "z_unpaired": r1(d / se),
            "dMMB": r1(a[0] - b[0]), "dSEED": r1(a[1] - b[1]), "dMMEP": r1(a[2] - b[2])}


s4 = {"N_MMB_assumed": N_MMB_ASSUME, "N_SEED_I": N_SEED_I, "MMEP_SE_at_1570": r1(mmep_se(1570)), "pairs": []}
t8 = lambda p, m: T8[(p, m)][1:4]
for a, b in [(("C-Abs", 144), ("Linear", 256)), (("C-Abs", 256), ("Linear", 256)), (("C-Abs", 144), ("Resampler", 144)),
             (("C-Abs", 64), ("Resampler", 64)), (("C-Abs", 256), ("Resampler", 256)), (("C-Abs", 400), ("Resampler", 400)),
             (("Resampler", 256), ("Linear", 256)), (("C-Abs", 400), ("C-Abs", 256)), (("C-Abs", 256), ("C-Abs", 144)),
             (("C-Abs", 144), ("C-Abs", 64)), (("Resampler", 64), ("Resampler", 144))]:
    s4["pairs"].append(diff_row(f"{a[0]} {a[1]}", t8(*a), f"{b[0]} {b[1]}", t8(*b)))
# MMB 문항 수 민감도: C-Abs 144 vs Linear 256
s4["sens_nMMB"] = {n: diff_row("C-Abs 144", t8("C-Abs", 144), "Linear 256", t8("Linear", 256), n_mmb=n)["z_unpaired"] for n in (900, 1164, 1500)}
# 표 9
s4["table9"] = []
base = T9["ResNet (C-Abs)"][:3]
for k, v in T9.items():
    if k == "ResNet (C-Abs)":
        continue
    s4["table9"].append(diff_row("ResNet (C-Abs)", base, k, v[:3]))
# 표 5, 표 10 (기본값 대비)
s4["table5_vs_default"] = []
for k, v in T5.items():
    s4["table5_vs_default"].append(diff_row(k, v[:3], "default", T9["ResNet (C-Abs)"][:3]))
s4["table10_vs_default"] = []
for k, v in T10.items():
    if k == "default":
        continue
    s4["table10_vs_default"].append(diff_row(k, v[:3], "default", T10["default"][:3]))
# 현실적 변동 참고: 기본값과 '거의 같다고 보이는' 설정들의 AvgN 퍼짐
near = [T10["default"][4], T10["(ii) last layer"][4], T10["(iii) LLaMA-2-chat"][4], T10["(v) pretrain 200k"][4], T10["(vi) inst 10k"][4],
        T10["(vi) inst 16k"][4], T5["5c coarse single"][3], T5["5c fine multi"][3], T5["5a per-dataset"][3]]
s4["near_default_avgn"] = {"values": near, "sd": r1(np.std(near, ddof=1)), "range": r1(max(near) - min(near))}
# 표 8: 단조성 위반
s4["monotonic"] = {
    "resampler": [T8[("Resampler", m)][4] for m in (64, 144, 256, 400)],
    "cabs": [T8[("C-Abs", m)][4] for m in (64, 144, 256, 400)],
}
R["S4"] = s4

# LLaVAW (n=60) 분산 참고: llava/ 분석의 부트스트랩 ±5.7 (95% 반폭, 단일 모델 67.3)
llavaw_se = 5.7 / 1.96
R["S4"]["LLaVAW_SE_single_model"] = r1(llavaw_se)
R["S4"]["LLaVAW_SE_diff_unpaired"] = r1(llavaw_se * math.sqrt(2))

# 표 1: 초록의 "significant gaps"
s4b = {}
se_mmb = math.sqrt(binom_se(73.6, N_MMB_ASSUME) ** 2 + binom_se(67.7, N_MMB_ASSUME) ** 2)
se_seed = math.sqrt(binom_se(68.6, N_SEED_I) ** 2 + binom_se(68.1, N_SEED_I) ** 2)
se_mmep = math.sqrt(mmep_se(1661) ** 2 + mmep_se(1531) ** 2)
se_w = llavaw_se * math.sqrt(2)
s4b["MMB"] = {"d": 5.9, "SE": r1(se_mmb), "z": r1(5.9 / se_mmb)}
s4b["SEED_I"] = {"d": 0.5, "SE": r1(se_seed), "z": r1(0.5 / se_seed)}
s4b["MMEP"] = {"d": 130, "SE": r1(se_mmep), "z": r1(130 / se_mmep)}
s4b["LLaVAW"] = {"d": 6.8, "SE": r1(se_w), "z": r1(6.8 / se_w)}
R["S4"]["table1_unpaired_z"] = s4b

# ---------------------------------------------------------------------------
# S5. 표 4 (데이터 절제)
# ---------------------------------------------------------------------------
T4 = {
    "D1": (69.2, 64.2, 1568, 1861, 64.5), "D2": (67.4, 63.1, 1454, 1754, 62.2), "D3": (68.8, 62.4, 1310, 1605, 67.0),
    "D4": (30.4, 20.8, 1536, 1829, 65.4), "D5": (68.5, 63.5, 1524, 1787, 67.0), "D6": (69.7, 63.9, 1540, 1846, 59.8),
    "D7": (70.0, 64.0, 1507, 1805, 51.9), "D8": (68.7, 64.5, 1559, 1851, 62.7), "D9": (70.0, 64.5, 1527, 1800, 26.1),
    "D10": (43.7, 0.0, 1123, 1441, 67.0),
}
s5 = {"rows": []}
for k, v in T4.items():
    if k == "D1":
        continue
    d = [v[i] - T4["D1"][i] for i in range(5)]
    s5["rows"].append({"row": k, "dMMB": r1(d[0]), "dSEED": r1(d[1]), "dMMEP": r1(d[2]), "dMME": r1(d[3]), "dLLaVAW": r1(d[4])})
# 화살표(↓)가 붙은 항목의 최소 하락폭과 붙지 않은 하락의 최대폭
marked = {"MMB": {1.8, 38.8, 25.5}, "SEED": {1.8, 43.4, 64.2}, "MMEP": {114, 258, 445}, "LLaVAW": {2.3, 4.7, 12.6, 1.8, 38.4}}
unmarked_drops = {"MMB": [], "SEED": [], "MMEP": [], "LLaVAW": []}
for k, v in T4.items():
    if k == "D1":
        continue
    for i, nm in enumerate(["MMB", "SEED", "MMEP"]):
        d = round(v[i] - T4["D1"][i], 1)
        if d < 0 and abs(d) not in marked[nm]:
            unmarked_drops[nm].append(abs(d))
    d = round(v[4] - T4["D1"][4], 1)
    if d < 0 and abs(d) not in marked["LLaVAW"]:
        unmarked_drops["LLaVAW"].append(abs(d))
s5["unmarked_drops"] = unmarked_drops
s5["note"] = "화살표는 대략 MMB/SEED 1.8점, MMEP 100점, LLaVAW 1.8점 이상의 하락에 붙음(경험적 임계, 통계 기준 아님)"
# 표본 오차: 기본값 대비 독립 SE (MMEP 는 mmep_se 근사)
s5["SE_unpaired_diff"] = {"MMB": r1(math.sqrt(2) * binom_se(69, N_MMB_ASSUME)), "SEED": r1(math.sqrt(2) * binom_se(64, N_SEED_I)),
                          "MMEP": r1(math.sqrt(2) * mmep_se(1500)), "LLaVAW": r1(llavaw_se * math.sqrt(2))}
# D4, D10: SEED 가 0.0 / 20.8 -> 형식(선택지 문자) 실패. 해당 열 평균(AvgN)에 섞이면 안 됨
R["S5"] = s5

# ---------------------------------------------------------------------------
# S6. 단계 시간과 토큰 수, 파라미터, FLOPs
# ---------------------------------------------------------------------------
s6 = {}
for proj in ("C-Abs", "Resampler"):
    Ms = np.array([64, 144, 256, 400], float)
    ts = np.array([T8[(proj, int(m))][0] for m in Ms])
    A = np.vstack([Ms, np.ones_like(Ms)]).T
    (a, c), res, *_ = np.linalg.lstsq(A, ts, rcond=None)
    pred = A @ np.array([a, c])
    s6[proj] = {"slope_s_per_token": round(float(a), 5), "intercept_s": r1(c), "max_abs_resid_s": round(float(np.abs(ts - pred).max()), 3),
                "R2": round(float(1 - ((ts - pred) ** 2).sum() / ((ts - ts.mean()) ** 2).sum()), 5)}
s6["linear256_vs_cabs256_overhead_s"] = r1(T8[("C-Abs", 256)][0] - T8[("Linear", 256)][0])
s6["cabs144_vs_linear256_speedup_pct"] = r1((1 - 2.23 / 3.04) * 100)
s6["token_ratio_144_over_256"] = r1(144 / 256 * 100)
s6["fixed_cost_share_at_256_pct"] = r1(s6["C-Abs"]["intercept_s"] / 3.07 * 100)
# FLOPs 타당성: Vicuna-7B(6.74B) 시각 토큰 1개의 추가 비용. LLM 동결이어도 활성값 역전파가 있고 gradient checkpointing(config) 재계산
P_LLM = 6.74e9
per_tok_fwd = 2 * P_LLM
bs_per_gpu = 32
for label, mult in (("fwd+bwd(act only)", 2), ("+recompute(grad ckpt)", 3)):
    f = bs_per_gpu * mult * per_tok_fwd
    s6[f"tflops_needed_per_extra_token_{label}"] = r1(f / 1e12)
    s6[f"implied_TFLOPs_per_s_{label}"] = r1(f / s6["C-Abs"]["slope_s_per_token"] / 1e12)
s6["A100_bf16_peak_TFLOPs"] = 312

# 파라미터 산술(코드의 resampler 구조, 한 층)
d = 1024
ff = 4096
per_layer = (
    2 * (2 * d)  # norm1, normk (weight+bias)
    + 3 * (d * d + d)  # q, k, v
    + (d * d + d)  # out_proj
    + 2 * d  # norm2
    + 2 * (d * ff + ff) + (ff * d + d) + 2 * ff  # w1, w3, w2, ffn_ln
)
layers = 6
res_params = layers * per_layer + (1024 * d + d) + (d * 4096 + 4096)  # visual_input_fc, visual_output_fc
s6["resampler_params_M"] = {"per_layer": round(per_layer / 1e6, 3), "total_without_queries": round(res_params / 1e6, 2), "paper_says_M": 105,
                           "queries_M144": round(144 * d / 1e6, 3)}
s6["linear_params_M"] = round((1024 * 4096 + 4096) / 1e6, 2)
# C-Abstractor: timm 0.9.8 RegStage(Bottleneck: bottle_ratio=1, group_size=1 -> 깊이별 3x3, se_ratio=0.25) x 3블록 x 2스테이지
# 블록: conv1 1x1(d*d) + conv2 3x3 깊이별(d*9) + SE(fc1 d*r+r, fc2 r*d+d) + conv3 1x1(d*d) + LayerNorm2d 3개(각 2d)
r = 256
blk = d * d + d * 9 + (d * r + r) + (r * d + d) + d * d + 3 * 2 * d
cabs_blocks = 2 * 3 * blk
cabs_readout = (1024 * 4096 + 4096) + (4096 * 4096 + 4096)
cabs_pos = 256 * 1024
s6["cabs_params_M"] = {"blocks": round(cabs_blocks / 1e6, 2), "readout_mlp": round(cabs_readout / 1e6, 2), "pos_emb_256": round(cabs_pos / 1e6, 2),
                       "total": round((cabs_blocks + cabs_readout + cabs_pos) / 1e6, 1)}
s6["mlp_params_M"] = {"2-layer": round(((1024 * 4096 + 4096) + (4096 * 4096 + 4096)) / 1e6, 1), "6-layer": round(((1024 * 4096 + 4096) + 5 * (4096 * 4096 + 4096)) / 1e6, 1)}
s6["cabs_mlp_readout_params_M"] = round(((1024 * 4096 + 4096) + (4096 * 4096 + 4096)) / 1e6, 2)
s6["cabs_note"] = "코드의 C-Abstractor 는 RegStage(timm 0.9.8 RegNet Bottleneck) 두 개 사이 적응 평균 풀링 뒤에 mlp_depth=2 읽기 MLP(위 파라미터)를 가짐. 논문 그림 4a 에는 읽기 MLP 가 없음"
R["S6"] = s6

# ---------------------------------------------------------------------------
# S7. 학습 자료량(표 11, 코드 config)
# ---------------------------------------------------------------------------
s7 = {
    "short_pretrain_samples_M": 50_000 * 256 / 1e6,
    "short_instruct_samples_M": 4_000 * 128 / 1e6,
    "long_pretrain_samples_M": 200_000 * 256 / 1e6,
    "long_instruct_samples_M": 10_000 * 128 / 1e6,
    "llava15_pretrain_samples_M": 0.558,  # LLaVA-1.5: 558K 정렬 데이터 1 에폭(llava/ 분석 참조)
    "llava15_instruct_samples_M": 0.665,  # 665K 1 에폭
}
s7["long_over_llava15_pretrain_x"] = r1(s7["long_pretrain_samples_M"] / s7["llava15_pretrain_samples_M"])
s7["long_over_llava15_instruct_x"] = r1(s7["long_instruct_samples_M"] / s7["llava15_instruct_samples_M"])
s7["short_over_llava15_instruct_x"] = r1(s7["short_instruct_samples_M"] / s7["llava15_instruct_samples_M"])
R["S7"] = s7

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({k: R[k] for k in ("S1",)}, indent=1, ensure_ascii=False)[:4000])
