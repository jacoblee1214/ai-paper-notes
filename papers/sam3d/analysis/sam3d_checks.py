"""SAM 3D (arXiv:2511.16624v2) 표 재계산과 통계 점검. 표준 라이브러리 + numpy(닫힌 식, 시뮬레이션 없음).
표 값은 논문 PDF에서 옮겼고, 그림 8·10·17 값은 그림에서 읽은 값이다(read_fig8.py, read_fig10.py)."""
import json, math, os
from math import sqrt, log10
import numpy as np

OUT = {}

def wilson(p, n, z=1.96):
    c = (p + z*z/(2*n)) / (1 + z*z/n)
    h = z*sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return (c-h, c+h)

def binom_two_sided(k, d):
    """McNemar 정확 검정: 불일치 d쌍 중 한쪽이 k 이상일 때 양측 p"""
    k = max(k, d-k)
    tail = sum(math.comb(d, i) for i in range(k, d+1)) / 2**d
    return min(1.0, 2*tail)

# ---- 표 2 (SA-3DAO 형상) ----
t2 = {"Trellis":[.1475,.1392,.0902,.2131], "HY3D-2.1":[.1399,.1266,.1126,.2432], "HY3D-2.0":[.1574,.1504,.0866,.2049],
      "Direct3D-S2":[.1513,.1465,.0962,.2160], "TripoSG":[.1533,.1445,.0844,.2057], "Hi3DGen":[.1629,.1531,.0937,.2134]}
s3 = [.2344,.2311,.0400,.1211]
names = ["F1@0.01","vIoU","Chamfer","EMD"]
rel = {}
for j, nm in enumerate(names):
    higher = j < 2
    vals = {k: v[j] for k, v in t2.items()}
    best = max(vals.values()) if higher else min(vals.values())
    bestk = [k for k, v in vals.items() if v == best][0]
    rel[nm] = {"best_baseline": bestk, "best_value": best, "sam3d": s3[j],
               "ratio": round(s3[j]/best if higher else best/s3[j], 3)}
OUT["table2"] = rel
OUT["table2_iso3d"] = {"ULIP": {"sam3d": .1488, "TripoSG": .1529, "HY3D-2.0": .1484, "diff_to_best": round(.1488-.1529, 4)},
                       "Uni3D": {"sam3d": .3707, "Trellis": .3698, "diff": round(.3707-.3698, 4)},
                       "note": "ISO3D는 101장. 항목별 표준편차 없음. 차이 .0009를 z=1.96으로 구별하려면 쌍 차이 표준편차가 약 %.4f 이하여야 함" % (0.0009*sqrt(101)/1.96)}

# ---- 표 3 (배치) ----
adds01_sa = {"Trellis+Megapose":.2831,"HY3D-2.0+Megapose":.3647,"HY3D-2.0+FoundationPose":.5396,"HY3D-2.1+FoundationPose":.4177,"SAM3D+FoundationPose":.5079,"SAM 3D":.7232}
adds01_adt = {"Trellis+Megapose":.1971,"HY3D-2.0+Megapose":.4211,"HY3D-2.0+FoundationPose":.5992,"HY3D-2.1+FoundationPose":.4129,"SAM3D+FoundationPose":.6495,"MIDI":.0175,"SAM 3D":.7673}
best_sa = max(v for k, v in adds01_sa.items() if k != "SAM 3D")
best_adt = max(v for k, v in adds01_adt.items() if k not in ("SAM 3D",))
mean_adds_sa, p_sa = .2661, .7232
tail_lb = (mean_adds_sa - 0.1*p_sa) / (1-p_sa)
OUT["table3"] = {
  "gap_vs_best_SA3DAO_ADDS01": round(.7232-best_sa, 4), "gap_vs_best_ADT_ADDS01_excl_SAM3D_pipeline": round(.7673-.5992, 4),
  "gap_vs_MIDI_ADT": round(.7673-.0175, 4), "text_claim": "ADD-S@0.1 2% -> 77% (MIDI 0.0175 -> SAM 3D 0.7673, ADT)",
  "gap_vs_best_nonSAM3D_pipeline_ADT": {"best": "HY3D-2.0+FoundationPose", "value": .5992},
  "SA3DAO_tail_mean_ADDS_lower_bound_in_diameters": round(tail_lb, 3),
  "note_tail": "성공(ADD-S<0.1) 72.3퍼센트가 평균에 최대 0.0723을 기여하므로 나머지 27.7퍼센트의 평균 ADD-S는 최소 %.2f 지름" % tail_lb,
}
# ---- 유효 표본 크기(소수 자리 격자) ----
def ns_for(v, dec, lo, hi, pct=False):
    res = []
    for n in range(lo, hi):
        for k in range(n+1):
            x = round(100*k/n, dec) if pct else round(k/n, dec)
            if x == v: res.append(n); break
    return res
OUT["granularity"] = {
  "table9_ADDS01_0.7545_0.7617_common_n": [n for n in ns_for(.7545,4,100,1700) if n in set(ns_for(.7617,4,100,1700))][:8],
  "table3_ADT_values_consistent_with_n1027": {k: (1027 in ns_for(v,4,1027,1028)) for k, v in adds01_adt.items()},
  "table3_SA3DAO_common_n_all_six_up_to_3000": [n for n in range(50,3000) if all(n in set(ns_for(v,4,n,n+1)) for v in adds01_sa.values())],
  "table8_min_common_n": {c: next(n for n in range(1,2000) if all(n in set(ns_for(v,1,n,n+1,pct=True)) for v in vals))
       for c, vals in {"ISO3D":[81.1,63.8,70.1,83.3],"PrefSet":[87.0,87.0,77.5,84.7],"SA-3DAO":[86.2,86.2,77.4,84.5],"LVIS":[89.1,89.1,85.7,88.3]}.items()},
}
# ---- 표 9: 시험 시점 최적화 ----
n_acc, n_all = 554, 1027
d_succ = round(.7617*n_acc) - round(.7545*n_acc)
OUT["table9"] = {
  "n_accepted": n_acc, "n_all": n_all, "accepted_share": round(n_acc/n_all, 3),
  "successes_before": round(.7545*n_acc), "successes_after": round(.7617*n_acc), "net_gain_instances": d_succ,
  "mcnemar_best_case_p_(b=net,c=0)": round(binom_two_sided(d_succ, d_succ), 4),
  "mcnemar_p_if_discordant_pairs": {str(d): round(binom_two_sided((d+d_succ)//2, d), 4) for d in (4, 6, 8, 12, 20) if (d+d_succ) % 2 == 0},
  "whole_set_ADDS01_gain_points": round(100*d_succ/n_all, 2),
  "whole_set_3DIoU_gain_if_rejected_unchanged": round((.5258-.4837)*n_acc/n_all, 4),
  "table3_ADT_SAM3D_row": {"3DIoU": .4970, "ICP": 15.2515, "ADDS": .0765, "ADDS01": .7673},
  "table9_base_row": {"3DIoU": .4837, "ICP": 14.4702, "ADDS": .08265, "ADDS01": .7545},
  "note": "수락 기준이 입력 마스크 IoU 증가이고 보고하는 2D IoU도 같은 마스크라 2D IoU 개선은 구성상 보장됨",
}
# ---- 표 4 대 표 7 ----
t4 = {"SFT(MITL)":[.2027,.2025,.0578,.1510], "DPO(MITL)":[.2156,.2156,.0498,.1367], "SFT(Art)":[.2331,.2337,.0445,.1257], "DPO(Art)":[.2344,.2311,.0400,.1211]}
t7 = {"w/o MITL-3DO":[.2211,.2220,.0486,.1338], "w/o Art-3DO":[.2027,.2025,.0578,.1510], "w/o DPO on MITL-3DO":[.2156,.2156,.0498,.1367]}
OUT["table4_vs_table7"] = {k: [r for r, v in t4.items() if v == w] for k, w in t7.items()}
OUT["table7_drops_F1_pct"] = {k: round(100*(w[0]-.2344)/.2344, 1) for k, w in t7.items()}
OUT["table4_stage_gain_F1"] = {"pre->mid": round(.1705-.1349,4), "mid->SFT_MITL": round(.2027-.1705,4), "SFT->DPO_MITL": round(.2156-.2027,4), "->SFT_Art": round(.2331-.2156,4), "->DPO_Art": round(.2344-.2331,4)}
OUT["table4_DPO_Art_vs_SFT_Art"] = {"vIoU": .2311-.2337, "note": "vIoU는 DPO(Art)에서 오히려 -0.0026(최고 굵은 표시는 SFT(Art))"}
# ---- 표 8·그림 9 ----
t8 = {"Trellis":[81.1,87.0,86.2,89.1], "HY3D-2.1":[63.8,87.0,86.2,89.1], "HY3D-2.0":[70.1,77.5,77.4,85.7], "Unitex":[83.3,84.7,84.5,88.3]}
OUT["table8"] = {"identical_rows": [k for k in ("Trellis","HY3D-2.1") if True], "identical_columns": ["PrefSet","SA-3DAO","LVIS"],
   "odds": {k: [round(x/(100-x), 2) for x in v] for k, v in t8.items()}}
# ---- 그림 8 (그림에서 읽은 값, 픽셀 측정) ----
fig8 = {"scene": {"ScenePref": (72.5, 4), "LVIS": (77.9, 4), "ADT": (85.5, 4)},
        "object": {"SA-3DAO": (88.0, 3), "ObjectPref": (78.4, 3), "LVIS": (77.1, 3), "ISO3D": (68.6, 3)}}
def share_model(p, m):
    if m == 4: return 0.5*p**3 + 0.25*p**2 + 0.25*p
    return (2/3)*p**2 + (1/3)*p
def solve(share, m):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo+hi)/2
        if share_model(mid, m) < share: lo = mid
        else: hi = mid
    return lo
f8 = {}
for grp, d in fig8.items():
    for k, (s, m) in d.items():
        p = solve(s/100, m)
        f8[f"{grp}/{k}"] = {"share_pct": s, "n_models": m, "share_vs_rest_odds": round(s/(100-s), 2),
                           "model_implied_pairwise_p": round(p, 3), "model_implied_odds": round(p/(1-p), 1)}
OUT["fig8"] = f8
ci = {}
for name, s, n in [("ISO3D n=101", 68.6, 101), ("ADT scene n=40", 85.5, 40), ("ADT instances n=1027", 85.5, 1027), ("LVIS n=1000", 77.1, 1000),
                   ("SA-3DAO n=1000", 88.0, 1000), ("SA-3DAO n=1000, 설계효과 1.8", 88.0, 1000/1.8)]:
    lo, hi = wilson(s/100, n); ci[name] = [round(100*lo, 1), round(100*hi, 1)]
OUT["fig8_wilson_assumed_n"] = ci
OUT["fig16_sa3dao"] = {"images_est": 350+98+53+31+13+8+2+1, "objects_est": 350+2*98+3*53+4*31+5*13+6*8+7*2+8*1,
                       "note": "그림 16 막대에서 읽은 값(±2). 객체 약 960–1000개가 약 555장 영상에 걸쳐 있어 영상 단위 군집이 있음"}
# ---- 그림 10 (Elo) ----
a = [1318.6,1428.0,1483.3,1576.6,1619.2,1696.4,1774.7]
b = [1389.8,1491.7,1549.8,1583.8,1592.8,1599.6]
x = np.arange(7); sl, ic = np.polyfit(x, a, 1)
res = np.array(a) - (sl*x+ic)
r2 = 1 - (res**2).sum()/((np.array(a)-np.mean(a))**2).sum()
OUT["fig10a"] = {"elo": a, "slope_per_checkpoint": round(float(sl), 1), "R2": round(float(r2), 4), "increments": [round(a[i+1]-a[i], 1) for i in range(6)],
                 "v6_minus_pretrain": round(a[-1]-a[0], 1), "odds_v6_vs_pretrain": round(10**((a[-1]-a[0])/400), 1),
                 "odds_5to1_elo": round(400*log10(5), 0), "odds_6to1_elo": round(400*log10(6), 0)}
incs = [round(b[i+1]-b[i], 1) for i in range(5)]
OUT["fig10b"] = {"elo": b, "retrieval_baseline_approx": 1405.7, "increments_Set1_to_Set4_excl_2xpre": [round(b[1]-b[0],1), round(b[2]-b[1],1), round(b[3]-b[2],1), round(b[5]-b[3],1)],
                 "ratio_successive": [round((b[2]-b[1])/(b[1]-b[0]),2), round((b[3]-b[2])/(b[2]-b[1]),2), round((b[5]-b[3])/(b[3]-b[2]),2)],
                 "SetSizes": "논문에 없음"}
# ---- 그림 17 대 표 4 ----
OUT["fig17"] = {"DPO_MITL_fig17": 32.8, "from_table4_WR66.4_net_margin": round(2*66.4-100, 1),
                "SFT_MITL_fig17": 6.8, "from_table4_WR66.9_net_margin": round(2*66.9-100, 1),
                "RP3DO_fig17_train_on_RP-FO": 9.2, "from_table4_WR60.7_net_margin": round(2*60.7-100, 1)}
# ---- 주석 규모 ----
t1, t2s, t3s = 10, 80, 150
shapes, layouts, texts, prefs, objs850, imgs360 = 3.14e6, 1.23e6, 1.0e5, 7e6, 8.5e5, 3.6e5
h2 = shapes*t2s/3600; h3 = layouts*t3s/3600; h1 = objs850*t1/3600
OUT["annotation"] = {
  "hours_stage2_shapes": round(h2), "hours_stage3_layouts": round(h3), "hours_stage1_850K_objects": round(h1),
  "total_hours_lower_bound": round(h1+h2+h3), "person_years_2080h": round((h1+h2+h3)/2080, 1),
  "shapes_per_object_instance": round(shapes/objs850, 2), "objects_per_image_A1": round(objs850/imgs360, 2),
  "text_images_vs_A1_images": "본문 ~1,000,000장 대 A.1 360,000장 대 표 5 SFT 0.5M장",
  "SFT_mesh_0.6M_over_3.14M": round(0.6e6/shapes, 3), "SFT_500K_cutoff_over_3.14M": round(0.5e6/shapes, 3),
  "DPO_44K_samples_over_7M_prefs": round(44e3/prefs, 4),
  "pairwise_comparisons_per_item_N6to10": [5, 9], "items_if_7M_prefs_are_comparisons_N8": round(prefs/7),
  "best_of_N_food_ratio": 36/4, "recovery_yield": "0% -> 86.8% (원래 실패 표본)",
  "agreement_VLM_DPO_human": {"VLM": 68.9, "DPO_implicit": 65.0, "human_human_upper": 75.0},
  "artist_vs_mitl_seconds": {"MITL_stage2+3": t2s+t3s, "artist_min": 300, "artist_max": 18000},
}
# ---- 학습 토큰 ----
OUT["tokens"] = {
  "pretrain_tokens_per_mesh_pass": round(2.5e12/(2.7e6*200)), "geometry_tokens_per_sample_shape+layout": 4097,
  "FO_100_epochs": round(2.4e12/(2.87e6*100)), "OSR_12_epochs": round(0.3e12/(2.38e6*12)), "SFT_100_epochs_0.6M": round(0.9e12/(0.6e6*100)),
  "mid_sum_T": 2.4+0.3, "total_geom_T": 2.5+2.4+0.3+0.9, "text_final_post_training_T": 0.5, "table5_SFT_T": 0.9,
  "RP3DO_samples_sum_M": 55.1+5.95,
  "note": "토큰 정의(조건 토큰 포함 여부)와 에폭이 표에 모두 없어 샘플당 토큰은 암시값일 뿐임",
}
# ---- 증류 NFE ----
OUT["distill"] = {"NFE_fm_25steps_cfg_first_half": 25*1.5, "speedup_4step": round(25*1.5/4, 2), "speedup_1step": round(25*1.5/1, 1),
                  "paper": {"4-step": 10, "1-step": 38}}
# ---- 표 10, 12 ----
OUT["table10"] = {"quat_to_6D": {"Chamfer_pct": round(100*(.0074-.0061)/.0061, 1), "ICP_Rot_pct": round(100*(15.5399-17.9585)/17.9585, 1)},
                  "6D_to_norm6D": {"Chamfer_pct": round(100*(.0049-.0074)/.0074, 1), "ICP_Rot_pct": round(100*(14.5946-15.5399)/15.5399, 1)}, "n": 216}
OUT["table12"] = {"tail": {"chamfer_pct": round(100*(.0053-.0059)/.0059, 1), "F1": [.39, .41]},
                  "epic": {"chamfer_pct": round(100*(.0090-.0094)/.0094, 1), "F1": [.30, .32]},
                  "sa3dao": {"chamfer_pct": round(100*(.0081-.0083)/.0083, 1), "F1": [.26, .26]},
                  "sa3dao_chamfer_vs_table4_final": {"table12": .0083, "table4": .0400, "ratio": round(.0400/.0083, 1)}}
# ---- 식 검산: ADD-S 구 평행이동 ----
c = np.linspace(-1, 1, 400001)
def adds_sphere(delta_over_d):
    r = 0.5; dlt = delta_over_d  # 지름 d=1
    dist = np.abs(np.sqrt(r*r + dlt*dlt - 2*r*dlt*c) - r)
    return float(dist.mean())  # 양방향 대칭이므로 같은 값, ADD-S = (m+m)/(2d)=m
OUT["adds_sphere"] = {f"{x}": round(adds_sphere(x), 4) for x in (0.05, 0.1, 0.2, 0.3, 0.4)}
# 통과 한계: ADD-S < 0.1 을 만족하는 최대 평행이동(지름 단위)
lo, hi = 0.0, 2.0
for _ in range(60):
    mid = (lo+hi)/2
    if adds_sphere(mid) < 0.1: lo = mid
    else: hi = mid
OUT["adds_sphere"]["max_translation_in_diameters_passing_ADDS<0.1"] = round(lo, 3)
# 흐름 일치 속도 식: x_tau = tau x1 + (1-tau) x0 의 도함수 = x1 - x0 (수치 미분 확인)
x0 = np.array([0.3, -1.2]); x1 = np.array([2.0, 0.5]); h = 1e-6
num = ((0.4+h)*x1 + (1-0.4-h)*x0 - (0.4*x1+(1-0.4)*x0))/h
OUT["flow_velocity_check"] = {"numeric": num.round(6).tolist(), "x1-x0": (x1-x0).tolist()}
json.dump(OUT, open(os.path.join(os.path.dirname(__file__), "sam3d_checks_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False))
