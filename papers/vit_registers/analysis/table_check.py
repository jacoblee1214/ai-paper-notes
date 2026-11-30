"""표 재계산: 차이, 표본 오차(이항 근사), FLOPs·메모리 오버헤드. 표본 수는 표준 평가 세트 크기 가정(기억 기반)."""
import json, math
from statistics import NormalDist
N = NormalDist()
def p2(z): return 2 * (1 - N.cdf(abs(z)))
out = {}

# --- Table 2a/2b: 논문 표 값 ---
t2 = {  # (ImageNet top1, ADE mIoU, NYUd rmse)
 "DeiT-III": (84.7, 38.9, 0.511), "DeiT-III+reg": (84.7, 39.1, 0.512),
 "OpenCLIP": (78.2, 26.6, 0.702), "OpenCLIP+reg": (78.1, 26.7, 0.661),
 "DINOv2": (84.3, 46.6, 0.378), "DINOv2+reg": (84.8, 47.9, 0.366)}
d2 = {}
for m in ["DeiT-III", "OpenCLIP", "DINOv2"]:
    a, b = t2[m], t2[m + "+reg"]
    d2[m] = {"imagenet": round(b[0]-a[0], 2), "ade_miou": round(b[1]-a[1], 2), "nyud_rmse": round(b[2]-a[2], 3),
             "nyud_rel_pct": round(100*(b[2]-a[2])/a[2], 1)}
# ImageNet val 50,000장: 비짝지음(보수), 짝지음(불일치율 가정)
NIN = 50000
for m in d2:
    a, b = t2[m][0]/100, t2[m+"+reg"][0]/100
    se_un = math.sqrt(a*(1-a)/NIN + b*(1-b)/NIN)
    d = b - a
    r = {"unpaired_se_pp": round(100*se_un, 3), "unpaired_z": round(d/se_un, 2), "unpaired_p": round(p2(d/se_un), 4)}
    for dis in (0.04, 0.08):  # 두 모델의 예측이 서로 다른 비율 가정
        se = math.sqrt(dis/NIN)
        r[f"paired_dis{int(dis*100)}_z"] = round(d/se, 2)
    d2[m]["imagenet_test"] = r
out["table2_deltas"] = d2
out["table2_single_acc_se_pp"] = round(100*math.sqrt(.847*.153/NIN), 3)

# Fig.8 값(그림에서 눈금으로 읽은 근사, +-0.02 imagenet, +-0.02 mIoU, +-0.005 rmse)
fig8 = {"n_reg": [0,1,2,4,8,16],
        "imagenet": [84.36,84.42,84.61,84.60,84.64,84.79],
        "seg_miou": [66.00,66.67,66.69,66.88,66.75,66.75],
        "depth_rmse": [2.85,2.75,2.77,2.755,2.73,2.76]}
out["fig8_read_from_plot"] = fig8
out["fig8_vs_table2_dinov2"] = {"imagenet_0reg_fig8": 84.36, "imagenet_0reg_table2": 84.3,
    "imagenet_4reg_fig8": 84.60, "imagenet_4reg_table2": 84.8,
    "gap_4reg_pp": round(84.8-84.60, 2), "note": "같은 ViT-L/14 4 registers인데 두 곳 값이 0.2 %p 다름(프로토콜이나 실행이 다를 수 있음)"}
out["fig8_gain_4reg_vs_0"] = {"imagenet": round(84.60-84.36, 2), "seg": round(66.88-66.0, 2), "depth_rmse": round(2.755-2.85, 3)}
out["fig8_gain_1reg_vs_0"] = {"seg": round(66.67-66.0, 2), "depth_rmse": round(2.75-2.85, 3)}
out["fig8_share_of_gain_by_1reg"] = {"seg": round((66.67-66.0)/(66.88-66.0), 2), "depth": round((2.85-2.75)/(2.85-2.755), 2)}

# --- Table 3: corloc, 이진 비율, 이미지 수 가정 ---
t3 = {"VOC07": (5011, {"DeiT-III": (11.7, 27.1), "OpenCLIP": (38.8, 37.1), "DINOv2": (35.3, 55.4)}),
      "VOC12": (11540, {"DeiT-III": (13.1, 32.7), "OpenCLIP": (44.3, 42.0), "DINOv2": (40.2, 60.0)}),
      "COCO20k": (19817, {"DeiT-III": (10.7, 25.1), "OpenCLIP": (31.0, 27.9), "DINOv2": (26.9, 42.0)})}
r3 = {}
for ds, (n, d) in t3.items():
    for m, (a, b) in d.items():
        pa, pb = a/100, b/100
        se = math.sqrt(pa*(1-pa)/n + pb*(1-pb)/n)
        z = (pb-pa)/se
        r3[f"{ds}/{m}"] = {"n_images_assumed": n, "delta_pp": round(b-a, 1), "unpaired_se_pp": round(100*se, 2),
                           "z": round(z, 1), "p": float(f"{p2(z):.2g}"),
                           "ci95_pp": [round(100*((pb-pa)-1.96*se), 1), round(100*((pb-pa)+1.96*se), 1)]}
out["table3_corloc"] = r3

# --- Table 1 / 6: 평균±std(토큰 무작위 선택 분산만) ---
t6 = {  # dataset: (normal mean, sd, outlier mean, sd, cls)
 "Airc": (17.1,.5,79.1,.5,87.3), "CF10": (97.1,.1,99.3,0.0,99.4), "CF100": (81.3,.3,93.7,.3,94.5),
 "CUB": (18.6,.6,84.9,2.1,91.3), "Cal101": (73.2,1.3,97.6,.7,96.9), "Cars": (10.8,.3,85.2,.9,91.5),
 "DTD": (63.1,.8,84.9,.9,85.2), "Flow": (59.5,1.2,99.6,0.0,99.7), "Food": (74.2,.3,93.5,.2,94.7),
 "IN1k": (65.8,.1,69.0,.7,86.0), "P205": (53.1,.3,55.1,1.0,66.4), "Pets": (47.8,.5,94.1,.2,96.9),
 "SUN": (37.7,.3,78.5,.2,78.6), "VOC": (70.8,.5,89.7,.1,89.1)}
r6 = {}
for k, (nm, ns, om, os_, c) in t6.items():
    gap = om - nm
    sd = math.sqrt(ns**2 + os_**2)
    r6[k] = {"gap_outlier_minus_normal": round(gap, 1), "gap_over_token_sd": round(gap/sd, 1) if sd else None,
             "outlier_vs_cls": round(om - c, 1), "outlier_recovers_pct_of_cls_gap": round(100*(om-nm)/(c-nm), 1) if c != nm else None}
out["table1_6_probe"] = r6
out["table1_small_gap_sets"] = [k for k, v in r6.items() if v["gap_outlier_minus_normal"] < 10]
out["table1_outlier_ge_cls"] = [k for k, v in r6.items() if v["outlier_vs_cls"] >= 0]

# --- Table 4/5 ---
out["table4_aircraft"] = {"cls_0reg": 84.6, "cls_1reg": 85.2, "reg_1reg": 71.1, "outlier_0reg": 73.3,
                          "reg_minus_outlier": round(71.1-73.3, 1), "cls_delta": round(85.2-84.6, 1), "note": "단일 실행, Aircraft 한 데이터셋, 오차 없음"}
out["table5_local"] = {"pos_acc_0reg": 66.3, "pos_acc_4reg": 65.8, "recon_l2_0reg": 15.9, "recon_l2_4reg": 16.0}
out["table1_vs_table5_pos_acc"] = {"table1_normal_pos_acc_dinov2_g": 41.7, "table1_outlier_pos_acc": 22.8, "table5_nonoutlier_pos_acc_L": 66.3,
    "note": "표 1(그림 5b)은 ViT-g, 표 5는 ViT-L 계열로 모델이 달라 직접 비교 불가. 위치 예측 정확도가 41.7 대 66.3으로 크게 다르다는 점만 기록"}

# --- 고노름 비율 ---
out["outlier_fraction"] = {"fig3_threshold": 150, "fraction_pct": 2.37}
for res, name in ((224, "224"), (518, "518")):
    npatch = (res//14)**2
    out["outlier_fraction"][f"expected_outliers_per_image_{name}px_patch14"] = round(npatch*0.0237, 1)
    out["outlier_fraction"][f"n_patches_{name}px"] = npatch
out["outlier_fraction"]["note"] = "그림 3의 해상도는 본문에 없음. 이미지당 고노름 토큰이 register 4개보다 많을 수 있음"

# --- FLOPs, 메모리 ---
def macs(L, d, T, mlp_mult=4.0):
    # 블록당: QKV+proj 4d^2 T, MLP 2*mlp_mult*d^2 T, attention 2 T^2 d
    return L*((4 + 2*mlp_mult)*d*d*T + 2*d*T*T)
cfg = {"ViT-S/14": (12, 384), "ViT-B/14": (12, 768), "ViT-L/14": (24, 1024), "ViT-g/14(SwiGLU 4096)": (40, 1536)}
fl = {}
for name, (L, d) in cfg.items():
    mm = 4.0 if "g/14" not in name else 4096*3/(d*2)  # SwiGLU 3행렬 -> 같은 MACs로 등가
    for res in (224, 518):
        T0 = (res//14)**2 + 1
        base = macs(L, d, T0, mm)
        for n in (1, 2, 4, 8, 16):
            fl[f"{name}/{res}px/n={n}"] = round(100*(macs(L, d, T0+n, mm)/base - 1), 2)
out["flops_overhead_pct"] = fl
# 파라미터: n*d 추가
out["param_overhead_pct"] = {f"{k}/n=4": round(100*4*d/ (L*12*d*d), 4) for k, (L, d) in cfg.items()}
# 활성·KV 메모리: 토큰 수에 비례(블록당 KV 2*T*d)
out["token_count_overhead_pct"] = {f"{res}px/n={n}": round(100*n/((res//14)**2+1), 2) for res in (224, 518) for n in (1, 4, 16)}
# 로봇식: 224 입력 14x14 패치 SigLIP/DINOv2 224px (16x16=256), 4 reg 추가 시 LLM 쪽 토큰이 늘지 않음을 전제(레지스터 출력 버림)
out["note_vla"] = "register 출력은 버려지므로 LLM 입력 토큰 수는 그대로. 비용은 비전 인코더 내부 토큰 수 +n뿐"

# --- 공식 모델 카드(repo README)의 ImageNet 표 ---
card = {"S": ((79.0, 81.1), (79.1, 80.9)), "B": ((82.1, 84.5), (82.0, 84.6)), "L": ((83.5, 86.3), (83.8, 86.7)), "g": ((83.5, 86.5), (83.7, 87.1))}
out["model_card_imagenet"] = {k: {"knn_delta": round(b[0]-a[0], 1), "linear_delta": round(b[1]-a[1], 1)} for k, (a, b) in card.items()}
out["model_card_note"] = "S 는 -0.2(선형), 증류 모델 S/B는 증가가 없거나 음수, L·g에서만 +0.4·+0.6"

json.dump(out, open("table_check_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ["table2_deltas", "table3_corloc", "flops_overhead_pct", "table1_small_gap_sets", "table1_outlier_ge_cls", "outlier_fraction", "param_overhead_pct", "token_count_overhead_pct"]}, ensure_ascii=False, indent=0)[:6000])
