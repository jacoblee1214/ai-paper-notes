"""Grounding DINO (arXiv:2303.05499v5) 표 재계산과 계산량·파라미터 산술.

numpy만 쓰고 모델 추론, 학습, 무작위 표본 추출은 하지 않는다. 구간은 닫힌 식과 정확 열거(동적계획)로만 만든다.
입력: odinw_tables.json (extract_tables.py가 paper.txt에서 읽은 값), 나머지 표 값은 논문 표를 그대로 옮긴 것이다.
출력: grounding_dino_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OD = json.loads((HERE / "odinw_tables.json").read_text())
R = {}


# ---------------------------------------------------------------- 공통 도구
def median(x):
    return float(np.median(np.asarray(x, float)))


def sign_test_p(wins, losses):
    """양측 정확 부호 검정 (동률 제외)."""
    n = wins + losses
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilcoxon_exact_p(d):
    """윌콕슨 부호순위 정확 양측 p. 동률 순위는 평균 순위의 2배 정수로 바꿔 동적계획으로 센다."""
    d = np.asarray([x for x in d if x != 0], float)
    n = len(d)
    a = np.abs(d)
    order = np.argsort(a, kind="stable")
    ranks = np.empty(n)
    i = 0
    srt = a[order]
    while i < n:
        j = i
        while j + 1 < n and srt[j + 1] == srt[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r2 = np.rint(ranks * 2).astype(int)  # 2배 정수 순위
    tot = int(r2.sum())
    ways = np.zeros(tot + 1, dtype=object)
    ways[0] = 1
    for r in r2:
        new = ways.copy()
        new[r:] = new[r:] + ways[: tot + 1 - r]
        ways = new
    w_plus = int(r2[d > 0].sum())
    total = 2 ** n
    lo = sum(ways[: min(w_plus, tot - w_plus) + 1])
    return min(1.0, 2 * float(lo) / total), w_plus / 2


def paired_t(d):
    d = np.asarray(d, float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    return float(d.mean()), float(se), float(d.mean() / se)


# ---------------------------------------------------------------- 1. ODinW 표 4, 12-14, 18
t12 = list(OD["table12_T_O365_GoldG"].values())
t13 = list(OD["table13_T_O365_GoldG_Cap4M"].values())
t14 = list(OD["table14_L_O365_OI_GoldG_Cap4M_COCO_RefC"].values())
names = list(OD["table12_T_O365_GoldG"].keys())
t18 = OD["table18_GLIPT_vs_GDINOT"]
glip = [v["glip_t"] for v in t18.values()]
gd18 = [v["gdino_t"] for v in t18.values()]

res = {}
res["recomputed"] = {
    "T_O365_GoldG(표12)": {"avg": round(float(np.mean(t12)), 2), "median": median(t12), "reported_table4": [20.0, 9.5]},
    "T_O365_GoldG_Cap4M(표13)": {"avg": round(float(np.mean(t13)), 2), "median": median(t13), "reported_table4": [22.3, 11.9]},
    "L(표14)": {"avg": round(float(np.mean(t14)), 2), "median": median(t14), "reported_table4": [26.1, 18.4]},
    "GLIP-T(표18)": {"avg": round(float(np.mean(glip)), 2), "median": median(glip), "reported": [19.6, 5.1]},
}
res["table18_gdino_equals_table13_positionwise"] = bool(np.allclose(gd18, t13))

# 평균이 데이터셋 소수에 얼마나 기대는가
def top_share(x, k):
    s = np.sort(np.asarray(x))[::-1]
    return float(s[:k].sum() / s.sum())

res["mean_concentration"] = {
    "L: 상위 5개 데이터셋이 AP 합에서 차지하는 비율": round(top_share(t14, 5), 3),
    "T(Cap4M): 상위 5개 비율": round(top_share(t13, 5), 3),
    "L: 데이터셋 AP의 표준편차": round(float(np.std(t14, ddof=1)), 2),
    "T(Cap4M): 표준편차": round(float(np.std(t13, ddof=1)), 2),
    "GLIP-T: 표준편차": round(float(np.std(glip, ddof=1)), 2),
    "L: 데이터셋 평균의 표준오차(데이터셋 간 변동 기준)": round(float(np.std(t14, ddof=1) / math.sqrt(35)), 2),
    "L: AP 10 미만 데이터셋 수": int(sum(1 for v in t14 if v < 10)),
    "T(Cap4M): AP 10 미만 데이터셋 수": int(sum(1 for v in t13 if v < 10)),
    "GLIP-T: AP 10 미만 데이터셋 수": int(sum(1 for v in glip if v < 10)),
}

# 중앙값이 놓인 자리의 이웃 값 (중앙값 격차가 얼마나 불안정한가)
def around_median(x):
    s = sorted(x)
    return {"16-20번째 값": s[15:20]}

res["median_neighbors"] = {"GLIP-T": around_median(glip), "T_Cap4M": around_median(t13), "L": around_median(t14)}

# GLIP-T 대 Grounding DINO-T (같은 사전학습 O365,GoldG,Cap4M), 데이터셋 짝 비교
d = np.array(gd18) - np.array(glip)
w = int((d > 0).sum()); l = int((d < 0).sum())
p_w, wplus = wilcoxon_exact_p(d)
m, se, t = paired_t(d)
order = np.argsort(-d)
res["glip_vs_gdino_T_paired"] = {
    "n": 35, "gdino_wins": w, "glip_wins": l, "ties": int((d == 0).sum()),
    "mean_diff": round(m, 2), "se_of_mean_diff": round(se, 2), "t_stat": round(t, 2),
    "sign_test_p": round(sign_test_p(w, l), 4), "wilcoxon_exact_p": round(p_w, 4),
    "median_diff": median(d),
    "largest_gains": [(list(t18.keys())[i], round(float(d[i]), 2)) for i in order[:6]],
    "largest_losses": [(list(t18.keys())[i], round(float(d[i]), 2)) for i in order[::-1][:4]],
    "mean_diff_without_top5_gain_datasets": round(float(np.sort(d)[:-5].mean()), 2),
    "share_of_total_gain_from_top5": round(float(np.sort(d)[::-1][:5].sum() / d.sum()), 3),
}

# Table 4 설명: GLIPv2-T와 평균 22.3으로 같고 중앙값 11.9 대 8.9. 중앙값은 분산이 아니다.
res["median_is_not_consistency"] = {
    "논문 해석": "중앙값이 높으면 데이터셋 간 성능이 더 일정하다(§4.2)",
    "GDINO-T 평균 대비 중앙값 비": round(11.9 / 22.3, 2),
    "GLIP-T 평균 대비 중앙값 비": round(5.1 / 19.6, 2),
    "GDINO-T 변동계수(표준편차/평균, 표 13)": round(float(np.std(t13, ddof=1) / np.mean(t13)), 2),
    "GLIP-T 변동계수(표 18)": round(float(np.std(glip, ddof=1) / np.mean(glip)), 2),
}

# 사전학습 데이터 겹침 가능 데이터셋 (이름 기준; 확인은 R1)
overlap = ["ShellfishOpenImages", "VehiclesOpenImages", "PascalVOC"]
idx_ov = [names.index(n) for n in overlap]
mask = np.ones(35, bool)
mask[idx_ov] = False
res["L_vs_T_decomposition"] = {
    "L 평균 - T(Cap4M) 평균": round(float(np.mean(t14) - np.mean(t13)), 2),
    "겹침 의심 데이터셋": overlap,
    "겹침 의심 3개의 L-T 차 (각각)": {n: round(float(t14[names.index(n)] - t13[names.index(n)]), 2) for n in overlap},
    "겹침 의심 3개가 평균 차에 기여하는 점수": round(float(sum(t14[i] - t13[i] for i in idx_ov) / 35), 2),
    "겹침 의심 3개를 뺀 32개 평균 L": round(float(np.mean(np.array(t14)[mask])), 2),
    "겹침 의심 3개를 뺀 32개 평균 T(Cap4M)": round(float(np.mean(np.array(t13)[mask])), 2),
    "L 평균 - Florence 25.8": round(float(np.mean(t14)) - 25.8, 2),
    "L 평균 - DetCLIP 24.9": round(float(np.mean(t14)) - 24.9, 2),
    "L이 T(Cap4M)보다 낮은 데이터셋 수": int(sum(1 for a, b in zip(t14, t13) if a < b)),
    "ShellfishOpenImages 하나를 뺀 34개 평균 차": round(float((sum(t14) - t14[names.index('ShellfishOpenImages')] - sum(t13) + t13[names.index('ShellfishOpenImages')]) / 34), 2),
}
R["odinw"] = res

# ---------------------------------------------------------------- 2. 표 6, 7, 9, 15, 2, 3
r2 = {}
# 같은 설정(Swin-T, O365만, 제로샷 LVIS minival AP)을 세 표가 다르게 보고
lvis_same = {"표7 #0": 16.1, "표9 from scratch O365": 16.2, "표15 query 900": 15.8}
r2["same_config_LVIS_AP_three_tables"] = {
    **lvis_same, "최대-최소": round(max(lvis_same.values()) - min(lvis_same.values()), 2),
    "표 7 절제 차이": {"encoder fusion 제거": round(16.1 - 13.1, 1), "static query selection": round(16.1 - 13.6, 1),
                      "text cross-attention 제거": round(16.1 - 14.3, 1), "word-level prompt": round(16.1 - 15.6, 1)},
    "본문 §4.5의 수치": {"언어 유도 질의 선택": 3.0, "text cross-attention": 1.8, "sub-sentence": 0.5},
}
r2["table7_COCO_ablation_gaps"] = {"zero-shot": {k: round(46.7 - v, 1) for k, v in {"w/o encoder fusion": 45.8, "static query": 46.3, "w/o text CA": 46.1, "word-level": 46.4}.items()},
                                   "fine-tune": {k: round(56.9 - v, 1) for k, v in {"w/o encoder fusion": 56.1, "static query": 56.6, "w/o text CA": 56.3, "word-level": 56.6}.items()}}
# COCO val2017 5,000장. AP 차이의 단일 실행 오차는 보고되지 않았다. 닫힌 식으로 얻을 수 있는 것은 없음.
# 표 2 본문 주장
r2["table2_claims"] = {
    "GDINO-T(O365) - DINO-T(O365) 제로샷": round(46.7 - 46.2, 1),
    "GDINO-T(O365) - GLIP-T(B)(O365) 제로샷": round(46.7 - 44.9, 1),
    "GDINO-T(O365,GoldG) - GLIP-T(C)(O365,GoldG) 제로샷": round(48.1 - 46.7, 1),
    "GDINO-T 접지 데이터 효과 48.1-46.7": round(48.1 - 46.7, 1),
    "GDINO-L 52.5 - GLIP-L 49.8": round(52.5 - 49.8, 1),
    "GDINO-L 미세조정 62.6 - DINO 62.5": round(62.6 - 62.5, 1),
    "GDINO-T 미세조정 56.9 - DINO(Swin-T) 56.9": round(56.9 - 56.9, 1),
    "GDINO-T Cap4M 효과(제로샷) 48.4-48.1": round(48.4 - 48.1, 1),
}
# 사전학습 데이터 차이를 같은 표에서 비교
r2["table2_data_mismatch"] = {
    "GLIP-L": "FourODs,GoldG,Cap24M (Cap24M)", "GDINO-L(52.5)": "O365v2,OI,GoldG (캡션 없음)",
    "해석": "52.5는 캡션 데이터 없는 행이고 GLIP-L 49.8은 캡션 24M을 쓴다. 데이터 구성이 달라 +2.7은 구조 효과만이 아니다",
}
# 표 3 LVIS: AP와 APr/APc/APf의 가중 일관성
lvis_rows = {
    "GLIP-T(C) 0shot": (24.9, 17.7, 19.5, 31.0), "GLIP-T 0shot": (26.0, 20.8, 21.4, 31.0),
    "DetCLIPv2-T 0shot": (40.4, 36.0, 41.7, 40.0), "GDINO-T O365,GoldG 0shot": (25.6, 14.4, 19.6, 32.2),
    "GDINO-T +Cap4M 0shot": (27.4, 18.1, 23.3, 32.7), "GDINO-L 0shot": (33.9, 22.2, 30.7, 38.8),
    "MDETR ft": (24.2, 20.9, 24.9, 24.3), "MaskRCNN ft": (33.3, 26.3, 34.0, 33.9),
    "DetCLIPv2-T ft": (50.7, 44.3, 52.4, 50.3), "GDINO-T ft": (52.1, 35.4, 51.3, 55.7),
    "표17 GDINO-T IN22K-LVIS 0shot": (40.6, 38.5, 41.1, 40.4), "표17 GDINO-T ft": (54.5, 47.3, 53.9, 56.1),
    "표15 O365 900 queries": (15.8, 9.4, 22.9, 28.4), "표15 1200": (15.7, 9.0, 23.1, 29.1), "표15 1500": (15.8, 9.2, 23.0, 29.0),
}
def fit_w(keys):
    A = np.array([lvis_rows[k][1:] for k in keys])
    y = np.array([lvis_rows[k][0] for k in keys])
    B = A[:, :2] - A[:, [2]]
    w12, *_ = np.linalg.lstsq(B, y - A[:, 2], rcond=None)
    w = np.array([w12[0], w12[1], 1 - w12.sum()])
    return w, y - A @ w


t3_keys = [k for k in lvis_rows if not k.startswith("표15")]
t15_keys = [k for k in lvis_rows if k.startswith("표15")]
w3, res3 = fit_w(t3_keys)
w15, res15 = fit_w(t15_keys)
w_lvis = np.array([337, 461, 405]) / 1203
pred15 = {k: round(float(np.array(lvis_rows[k][1:]) @ w3), 1) for k in t15_keys}
r2["lvis_ap_vs_subsets"] = {
    "가정": "같은 minival에서 AP가 APr/APc/APf의 고정 가중 평균이면 모든 행이 한 가중치로 설명된다",
    "표 3과 표 17의 12행 합 1 제약 가중치(r,c,f)": [round(float(x), 3) for x in w3],
    "그 12행 잔차 최대 절대": round(float(np.abs(res3).max()), 2),
    "행별 잔차": {k: round(float(r), 2) for k, r in zip(t3_keys, res3)},
    "표 15의 3행만으로 맞춘 가중치(r,c,f)": [round(float(x), 3) for x in w15],
    "표 15 행의 표 3 가중치 예측 AP": pred15,
    "표 15 행의 보고 AP": {k: lvis_rows[k][0] for k in t15_keys},
    "LVIS v1 전체 범주 수 비 337/461/405": [round(float(x), 3) for x in w_lvis],
    "해석": "표 3은 희귀 약 8%, 보통 약 43%, 빈번 약 49% 가중으로 일관된다(minival에 유효한 희귀 범주가 적다는 뜻으로 보이며 데이터 문서 확인 필요, R2). 표 15는 이 가중으로 맞지 않는다",
}
r2["lvis_rare_vs_overall"] = {
    "GDINO-T(O365,GoldG) APr - GLIP-T(C) APr": round(14.4 - 17.7, 1),
    "GDINO-T(O365,GoldG) APf - GLIP-T(C) APf": round(32.2 - 31.0, 1),
    "GDINO-T(O365,GoldG) AP - GLIP-T(C) AP": round(25.6 - 24.9, 1),
    "GDINO-T 희귀 -3.3이 AP에 미치는 몫(가중 8.5%)": round(0.085 * (14.4 - 17.7), 2),
    "GDINO-T 빈번 +1.2가 AP에 미치는 몫(가중 48.5%)": round(0.485 * (32.2 - 31.0), 2),
    "DetCLIPv2-T 0shot AP - GDINO-L 0shot AP": round(40.4 - 33.9, 1),
}
# 표 6: COCO·RefC를 추가한 효과(Swin-T)
r2["table6_data_addition_T"] = {
    "RefC 추가: COCO 0shot, LVIS, ODinW 변화": [round(48.5 - 48.1, 1), round(21.9 - 25.6, 1), round(17.7 - 20.0, 1)],
    "RefC+COCO 추가: COCO 0shot, LVIS, ODinW 변화": [round(56.1 - 48.1, 1), round(22.3 - 25.6, 1), round(17.4 - 20.0, 1)],
    "해석": "COCO·RefC를 넣으면 T에서 ODinW와 LVIS가 내려간다. L의 26.1과 33.9는 이 두 데이터를 쓰고도 나온 값이다",
}
# 표 9: DINO 사전학습 초기화
r2["table9"] = {"from_scratch O365,GoldG": (48.1, 25.6, 20.0), "from DINO O365,GoldG": (46.4, 26.1, 18.5),
                "LVIS 차": round(26.1 - 25.6, 1), "ODinW 차": round(18.5 - 20.0, 1), "COCO 차": round(46.4 - 48.1, 1)}
# 표 11: 닫힌 집합
r2["table11_closed_set_R50_12ep"] = {"GDINO-4scale - DINO-4scale": round(48.1 - 49.0, 1)}
R["tables"] = r2

# ---------------------------------------------------------------- 3. 표 5 REC 표본 오차 (표준 분할 크기 사용)
split_n = {"refcoco_val": 10834, "refcoco_testA": 5657, "refcoco_testB": 5095,
           "refcocoplus_val": 10758, "refcocoplus_testA": 5726, "refcocoplus_testB": 4889,
           "refcocog_val": 4896, "refcocog_test": 9602}
glip_tb = [49.96, 54.69, 43.06, 49.01, 53.44, 43.42, 65.58, 66.08]
glip_t = [50.42, 54.30, 43.83, 49.50, 52.78, 44.59, 66.09, 66.89]
gdino_t = [50.41, 57.24, 43.21, 51.40, 57.59, 45.81, 67.46, 67.13]
rows = {}
n_sig = 0
for (k, n), a, b, c in zip(split_n.items(), glip_tb, glip_t, gdino_t):
    se = lambda p: math.sqrt(p * (1 - p) / n) * 100
    sd_unp = math.sqrt(se(a / 100) ** 2 + se(c / 100) ** 2)
    rows[k] = {"n": n, "GDINO-T minus GLIP-T(B), 같은 O365,GoldG": round(c - a, 2), "독립 가정 SE": round(sd_unp, 2),
               "|z|(독립 가정, 보수적)": round(abs(c - a) / sd_unp, 2),
               "GDINO-T(O365,GoldG) minus GLIP-T(+Cap4M)": round(c - b, 2)}
    n_sig += abs(c - a) / sd_unp > 1.96
res5 = {"rows": rows, "독립 가정에서 |z|>1.96인 분할 수 / 8": n_sig,
        "GDINO-T가 GLIP-T(B)보다 높은 분할 수": sum(1 for a, c in zip(glip_tb, gdino_t) if c > a),
        "GDINO-T가 GLIP-T(+Cap4M)보다 높은 분할 수": sum(1 for b, c in zip(glip_t, gdino_t) if c > b),
        "주의": "분할 크기는 표준 RefCOCO/+/g(UNC, UMD) 값이다(R2에서 데이터 문서로 확인). 같은 이미지를 평가하므로 짝 SE는 이보다 작다"}
R["table5_REC"] = res5

# ---------------------------------------------------------------- 4. 계산량과 파라미터
def msdeform_params(d=256, L=4, H=8, P=4):
    return (d * (H * L * P * 2) + H * L * P * 2) + (d * (H * L * P) + H * L * P) + 2 * (d * d + d)


def mha_params(d):
    return 4 * (d * d + d)  # in_proj(3) + out_proj(1)


def ln(d):
    return 2 * d


def linear(i, o):
    return i * o + o


def swin_t_params(with_head=True):
    C, depths, heads, ws = 96, [2, 2, 6, 2], [3, 6, 12, 24], 7
    p = 4 * 4 * 3 * C + C + ln(C)  # patch embed + norm
    dim = C
    for s, (dpt, nh) in enumerate(zip(depths, heads)):
        for _ in range(dpt):
            p += ln(dim) + linear(dim, 3 * dim) + linear(dim, dim) + ((2 * ws - 1) ** 2) * nh  # attn + rel-pos table
            p += ln(dim) + linear(dim, 4 * dim) + linear(4 * dim, dim)
        if s < 3:
            p += ln(4 * dim) + 4 * dim * 2 * dim  # patch merging (no bias)
            dim *= 2
    p += ln(dim)  # final norm
    if with_head:
        p += linear(dim, 1000)
    return p


BERT_BASE = 109_482_240  # bert-base-uncased 전체(풀러 포함). 모델 카드 값
d = 256
enh_img = msdeform_params() + linear(d, 2048) + linear(2048, d) + 2 * ln(d)
enh_txt = mha_params(d) + linear(d, 1024) + linear(1024, d) + 2 * ln(d)
embed = 1024
enh_bi = 2 * ln(d) + 4 * linear(d, embed) + 2 * linear(embed, d) + 2 * d  # v_proj, l_proj, values_v, values_l / out_v, out_l / gamma 2개
enh_layer = enh_img + enh_txt + enh_bi
dec_layer = mha_params(d) + mha_params(d) + msdeform_params() + linear(d, 2048) + linear(2048, d) + 4 * ln(d)
mlp_ref = linear(2 * d, d) + linear(d, d)  # ref_point_head MLP(512,256,256,2)
bbox_mlp = linear(d, d) * 2 + linear(d, 4)  # MLP(256,256,4,3)
input_proj = sum(linear(c, d) + 2 * d for c in (192, 384, 768)) + (768 * d * 9 + d + 2 * d)
swin_no_head = swin_t_params(False)
parts = {
    "BERT-base(풀러 포함)": BERT_BASE,
    "Swin-T(분류 헤드 제외)": swin_no_head,
    "feat_map 768->256": linear(768, d),
    "input_proj 4단": input_proj,
    "특징 강화기 6층(이미지 변형 어텐션+FFN, 텍스트 SA+FFN, 양방향 교차)": 6 * enh_layer,
    "  그 중 양방향 교차 어텐션 6층": 6 * enh_bi,
    "디코더 6층": 6 * dec_layer,
    "ref_point_head + decoder norm": mlp_ref + ln(d),
    "bbox 헤드(공유 1개) + 인코더 출력 bbox 헤드(공유 안 함) ": 2 * bbox_mlp,
    "enc_output(선형+LN) + tgt_embed(900x256) + level_embed(4x256)": linear(d, d) + ln(d) + 900 * d + 4 * d,
}
total = sum(v for k, v in parts.items() if not k.startswith("  그 중"))
R["params"] = {
    "Swin-T 분류 헤드 포함 총합(검증: 알려진 28.29M)": swin_t_params(True),
    "구성별": {k: int(v) for k, v in parts.items()},
    "합계": int(total), "합계(M)": round(total / 1e6, 2), "논문 표 4·20": "172M",
    "차이(M)": round(total / 1e6 - 172, 2),
    "BERT 제외 합계(M)": round((total - BERT_BASE) / 1e6, 2),
    "DINO-Swin-T 논문 49M 대비: BERT·특징 강화기·텍스트 교차어텐션 제외 시": round((total - BERT_BASE - 6 * (enh_txt + enh_bi) - 6 * (mha_params(d) + ln(d)) - linear(768, d)) / 1e6, 2),
}


def ms_macs(nq, d=256, L=4, H=8, P=4, include_value=True, n_value=0):
    """MSDeformAttn MAC: 질의당 오프셋·가중치·출력 투영과 표본 보간(H*L*P*d/H 곱)."""
    per_q = d * (H * L * P * 2) + d * (H * L * P) + d * d + H * L * P * d // H * 1 * 1
    macs = nq * per_q
    if include_value:
        macs += n_value * d * d
    return macs


def model_macs(H_img, W_img, NT, nq=900, swin_gmac_224=4.5, bert_tokens=None):
    shapes = []
    for s in (8, 16, 32, 64):
        shapes.append((math.ceil(H_img / s), math.ceil(W_img / s)))
    NI = sum(h * w for h, w in shapes)
    d = 256
    lin = lambda n, i, o: n * i * o
    out = {"NI": NI}
    # 이미지 변형 자기어텐션 층 + FFN
    img = ms_macs(NI, n_value=NI) + lin(NI, d, 2048) + lin(NI, 2048, d)
    # 텍스트 층
    txt = lin(NT, d, 3 * d) + 2 * NT * NT * d + lin(NT, d, d) + lin(NT, d, 1024) + lin(NT, 1024, d)
    # 양방향 교차: 이미지 쪽 투영 3개 + 텍스트 쪽 투영 3개 + 점수 1회 + 값 가중합 2회
    bi_proj = lin(NI, d, embed) * 2 + lin(NI, embed, d) + lin(NT, d, embed) * 2 + lin(NT, embed, d)
    bi_att = 3 * NI * NT * embed
    out["enh_img_per_layer"] = img
    out["enh_txt_per_layer"] = txt
    out["bi_proj_per_layer"] = bi_proj
    out["bi_att_per_layer"] = bi_att
    enh = 6 * (img + txt + bi_proj + bi_att)
    out["enhancer_total"] = enh
    out["enhancer_bi_att_total"] = 6 * bi_att
    # 질의 선택: enc_output 선형(NI*d*d) + 점곱(NI*NT*d)
    out["query_selection"] = lin(NI, d, d) + NI * NT * d
    # 디코더
    dec_layer = (lin(nq, d, 3 * d) + 2 * nq * nq * d + lin(nq, d, d)  # 자기어텐션
                 + lin(nq, d, d) + lin(NT, d, 2 * d) + 2 * nq * NT * d + lin(nq, d, d)  # 텍스트 교차
                 + ms_macs(nq, n_value=NI)  # 이미지 교차(값 투영은 NI개)
                 + lin(nq, d, 2048) + lin(nq, 2048, d))
    out["decoder_total"] = 6 * dec_layer + 7 * (lin(nq, 2 * d, d) + lin(nq, d, d))  # ref_point_head 층마다
    # 헤드: 층마다 bbox MLP + 대조 점곱(nq*NT*d)
    out["heads"] = 6 * (2 * lin(nq, d, d) + lin(nq, d, 4) + nq * NT * d)
    # 입력 투영 (1x1 합성곱 3개 + 3x3 stride2)
    out["input_proj"] = sum(h * w * c * d for (h, w), c in zip(shapes[:3], (192, 384, 768))) + shapes[3][0] * shapes[3][1] * 768 * d * 9
    # 백본: Swin-T 4.5 GMAC(224x224, 분류) 비례 + 해상도 비례(근사)
    out["swin_t_approx"] = swin_gmac_224 * 1e9 * (H_img * W_img) / (224 * 224)
    out["bert"] = 12 * (4 * NT * 768 * 768 + 2 * NT * NT * 768 + 2 * NT * 768 * 3072)
    out["total"] = (out["enhancer_total"] + out["query_selection"] + out["decoder_total"] + out["heads"] + out["input_proj"]
                    + out["swin_t_approx"] + out["bert"] + lin(NT, 768, d))
    return out


comp = {}
for (Hh, Ww) in [(800, 1333), (640, 640)]:
    for NT in (32, 64, 128, 195, 256):
        o = model_macs(Hh, Ww, NT)
        comp[f"{Hh}x{Ww}_NT{NT}"] = {
            "NI": o["NI"], "총 GMAC": round(o["total"] / 1e9, 1),
            "특징 강화기 GMAC": round(o["enhancer_total"] / 1e9, 1),
            "  그 중 양방향 교차 점수·값 GMAC": round(o["enhancer_bi_att_total"] / 1e9, 1),
            "질의 선택 GMAC": round(o["query_selection"] / 1e9, 2),
            "디코더 GMAC": round(o["decoder_total"] / 1e9, 1),
            "백본 Swin-T 근사 GMAC": round(o["swin_t_approx"] / 1e9, 1),
            "교차 점수 비중(총합 대비)": round(o["enhancer_bi_att_total"] / o["total"], 3),
            "질의 선택 비중": round(o["query_selection"] / o["total"], 4),
        }
R["macs"] = comp
# 논문 표 20: GDINO-T 464 G, GLIP-T 488 G, FPS 8.37 대 6.11
R["table20_ratios"] = {"FLOPs 비 GDINO/GLIP": round(464 / 488, 3), "FPS 비 GDINO/GLIP": round(8.37 / 6.11, 3),
                       "파라미터 비": round(172 / 232, 3), "FPS를 FLOPs 비로 설명할 때 남는 배수": round((8.37 / 6.11) / (488 / 464), 3)}
# 텍스트 길이: COCO 80개 범주 프롬프트의 토큰 하한과 LVIS 1,203개 범주
coco_words = 80 + 24  # 범주 80개 이름의 낱말 수(두 낱말 이상 이름 24개의 추가 낱말) 근사: 아래에서 정확 계산
coco = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
assert len(coco) == 80
words = sum(len(c.split()) for c in coco)
lower = words + 80 + 2  # 낱말마다 최소 1토큰 + '.' 80개 + [CLS],[SEP]
R["prompt_length"] = {
    "COCO 범주 낱말 수": words, "COCO 프롬프트 토큰 하한(낱말 1토큰 가정)": lower,
    "256 한도까지 남는 토큰(하한 기준)": 256 - lower,
    "해석": "낱말이 BERT 하위 낱말로 쪼개지면 늘어난다(frisbee, skis, snowboard 등). 실제 길이는 토크나이저로 세야 한다(R3)",
    "LVIS 1203개 범주 토큰 하한(이름 1토큰 + '.')": 2 * 1203 + 2,
    "LVIS 최소 청크 수(256 한도)": math.ceil((2 * 1203 + 2) / 256),
    "LVIS 청크 수에 따른 이미지당 텍스트 의존 계산 배수(양방향 교차 점수)": "청크마다 특징 강화기 전체를 다시 계산하므로 청크 수배",
}
(HERE / "grounding_dino_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
print(json.dumps(R, indent=1, ensure_ascii=False, default=str)[:9000])
