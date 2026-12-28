"""TAPIR 검산: 지표 정의, 표 내부 일관성, 계산량·파라미터 수, 표본 오차 민감도, 실행 시간 표 적합.

실행: python3 analysis/tapir_checks.py  -> analysis/tapir_checks_results.json
표준 라이브러리만 쓴다. 모델은 만들지도 실행하지도 않는다. 표 수치는 논문(arXiv v2)에서 옮겼고,
구조 값은 공식 코드(google-deepmind/tapnet, repo/ 의 커밋은 README 참조)를 정적으로 읽어 옮겼다.
"""
import itertools
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("tapir_checks_results.json")
R = {}


def r1(x):
    return round(x, 1)


def r2(x):
    return round(x, 2)


# ============================================================ 0. 논문 표 옮김 (AJ, <δavg, OA)
# 열: Kinetics, Kubric, DAVIS, RGB-S (표 2, strided), 각 (AJ, dlt, OA)
T2 = {
    "COTR": [(19.0, 38.8, 57.4), (40.1, 60.7, 78.55), (35.4, 51.3, 80.2), (6.8, 13.5, 79.1)],
    "Kubric-VFS-Like": [(40.5, 59.0, 80.0), (51.9, 69.8, 84.6), (33.1, 48.5, 79.4), (57.9, 72.6, 91.9)],
    "RAFT": [(34.5, 52.5, 79.7), (41.2, 58.2, 86.4), (30.0, 46.3, 79.6), (44.0, 58.6, 90.4)],
    "PIPs": [(35.3, 54.8, 77.4), (59.1, 74.8, 88.6), (42.0, 59.4, 82.1), (37.3, 51.0, 91.6)],
    "TAP-Net": [(46.6, 60.9, 85.0), (65.4, 77.7, 93.0), (38.4, 53.1, 82.3), (59.9, 72.8, 90.4)],
    "TAPIR (MOVi-E)": [(57.1, 70.0, 87.6), (84.3, 91.8, 95.8), (59.8, 72.3, 87.6), (66.2, 77.4, 93.3)],
    "TAPIR (Panning)": [(57.2, 70.1, 87.8), (84.7, 92.1, 95.8), (61.3, 73.6, 88.8), (62.7, 74.6, 91.6)],
}
# 표 3 (query first), 열: Kinetics, DAVIS, RGB-S
T3 = {
    "TAP-Net": [(38.5, 54.4, 80.6), (33.0, 48.6, 78.8), (53.5, 68.1, 86.3)],
    "TAP-Net (Panning)": [(39.5, 56.2, 81.4), (36.0, 52.9, 80.1), (50.1, 65.7, 88.3)],
    "TAPIR (MOVi-E)": [(49.6, 64.2, 85.2), (55.3, 69.4, 84.4), (56.2, 70.0, 89.3)],
    "TAPIR (Panning)": [(49.6, 64.2, 85.0), (56.2, 70.0, 86.5), (55.5, 69.7, 88.0)],
}
# 표 4 고해상도, 열: Kinetics, DAVIS
T4 = {"256": [(57.2, 70.1, 87.8), (61.3, 73.6, 88.8)], "Hi-Res": [(60.0, 72.1, 86.7), (65.7, 77.6, 86.7)]}
# 표 5, 6, 7, 10-13, 8: AJ만, 열: Kinetics, DAVIS, RGB-S, Kubric
AJ = {
    "T5": {"PIPs": (35.3, 42.0, 37.3, 59.1), "TAP-Net": (48.3, 41.1, 59.2, 65.4), "Chain-Free PIPs": (47.2, 43.3, 61.3, 75.3),
           "Simple Combination": (52.9, 50.0, 62.7, 78.1), "TAPIR": (57.2, 61.3, 62.7, 84.7)},
    "T6": {"Full": (57.2, 61.3, 62.7, 84.7), "No Depthwise": (54.9, 53.8, 61.9, 79.7), "No Uncertainty": (54.4, 58.6, 61.5, 83.4),
           "No HiRes feat": (54.0, 54.0, 59.5, 80.4), "No TAP-Net init": (54.7, 59.3, 60.3, 84.1), "No Refinement": (48.1, 41.6, 60.3, 64.9)},
    "T7": {0: (48.1, 41.6, 60.3, 64.9), 1: (55.7, 55.0, 62.7, 80.1), 2: (56.7, 58.8, 62.0, 83.1), 3: (56.8, 60.6, 60.9, 84.1),
           4: (57.2, 61.3, 62.7, 84.7), 5: (57.8, 61.6, 61.5, 84.3), 6: (57.2, 60.4, 56.6, 82.9)},
    "T8": {"tuned MOVi-E": (60.2, 62.9, 73.3, 88.3), "tuned Panning": (58.2, 62.4, 69.1, 85.8)},
    "T10": {"TAPIR": (57.2, 61.3, 62.7, 84.7), "+RNN": (57.1, 61.1, 59.6, 84.6), "+RNN gating": (57.6, 61.1, 59.5, 84.5)},
    "T11": {"MLP Mixer": (54.9, 53.8, 61.9, 79.7), "Conv1D": (56.9, 60.9, 61.3, 84.6), "Depthwise": (57.2, 61.3, 62.7, 84.7)},
    "T12": {5: (57.2, 61.3, 62.7, 84.7), 4: (57.5, 61.3, 61.6, 84.9), 3: (57.9, 61.5, 63.0, 84.8), 2: (57.2, 61.0, 61.2, 84.4)},
    "T13": {"TAPIR": (57.2, 61.3, 62.7, 84.7), "No TSM": (57.1, 61.0, 59.4, 84.3)},
}

# ============================================================ 1. 지표 정의 검산 (전수 열거)
# 한 트랙, T=3 프레임. 프레임마다 (gt 보임, 예측 보임, 문턱 안) 3비트 -> 8^3 = 512 조합을 모두 확인한다.
# (a) 논문식 J = TP/(TP+FP+FN)  (b) 공식 코드식 J = TP/(gt_positives + FP)  (c) J <= frac_within
bad_eq = bad_le = n = 0
for combo in itertools.product(range(8), repeat=3):
    gt = [(c >> 2) & 1 for c in combo]
    pv = [(c >> 1) & 1 for c in combo]
    wi = [c & 1 for c in combo]
    V = sum(gt)
    if V == 0:
        continue
    n += 1
    TP = sum(1 for g, p, w in zip(gt, pv, wi) if g and p and w)
    FP = sum(1 for g, p, w in zip(gt, pv, wi) if p and (not g or not w))
    FN = sum(1 for g, p, w in zip(gt, pv, wi) if g and (not p or not w))
    j_paper = TP / (TP + FP + FN)
    j_code = TP / (V + FP)                 # 코드: gt_positives + false_positives
    f = sum(1 for g, w in zip(gt, wi) if g and w) / V
    bad_eq += abs(j_paper - j_code) > 1e-12
    bad_le += j_code > f + 1e-12
R["metric_enumeration"] = {"combos_with_visible_gt": n, "paper_vs_code_mismatch": bad_eq, "J_gt_frac_within_violations": bad_le,
                           "note": "예측이 보임인데 문턱 밖이면 FP 1과 FN 1을 모두 세므로 분모에 2번 들어간다(TP+FP+FN의 FN이 gt_positives에 이미 포함)."}

# 가림 예측이 완벽하면 J_δ = f/(2-f). 한 옥타브(오차 절반) 이동의 이득은 망원합(telescoping)으로 (J(f(32))-J(f(1)))/5 이하.
def J_perfect(f):
    return f / (2 - f)


def rayleigh_f(delta, sigma):
    return 1 - math.exp(-delta ** 2 / (2 * sigma ** 2))


TH = [1, 2, 4, 8, 16]
tel = {}
for sigma in (2.0, 4.0, 8.0):
    aj = sum(J_perfect(rayleigh_f(d, sigma)) for d in TH) / 5
    aj_half = sum(J_perfect(rayleigh_f(d, sigma / 2)) for d in TH) / 5   # 모든 점의 오차 척도를 절반으로
    dl = sum(rayleigh_f(d, sigma) for d in TH) / 5
    ub = (J_perfect(rayleigh_f(32, sigma)) - J_perfect(rayleigh_f(1, sigma))) / 5
    tel[f"sigma={sigma}"] = {"AJ(perfect OA)": r1(100 * aj), "AJ after halving error": r1(100 * aj_half), "gain": r1(100 * (aj_half - aj)),
                             "telescoping bound (J(f(32))-J(f(1)))/5": r1(100 * ub), "delta_avg": r1(100 * dl)}
R["perfect_OA_octave_shift"] = tel
R["perfect_OA_note"] = ("오차 분포를 레일리(닫힌 식)로 두면 척도 σ를 절반으로 줄이는 이득이 망원합 상한 (1-J(f(1)))/5 = 20점 미만과 일치한다. "
                        "'AJ 20점 향상은 모든 점이 다음 문턱으로 가야 한다'(논문 5.1)는 가림 예측이 완벽할 때 상한이며, 실제 OA는 완벽하지 않다.")

# AJ <= <δavg 를 논문 표의 모든 행에서 확인
viol = []
rows = 0
for tname, tab, cols in (("T2", T2, ["Kinetics", "Kubric", "DAVIS", "RGB-S"]), ("T3", T3, ["Kinetics", "DAVIS", "RGB-S"]),
                         ("T4", T4, ["Kinetics", "DAVIS"])):
    for m, vals in tab.items():
        for c, (a, d, o) in zip(cols, vals):
            rows += 1
            if a > d + 1e-9:
                viol.append((tname, m, c, a, d))
R["AJ_le_delta_avg"] = {"cells_checked": rows, "violations": viol}

# AJ 와 δavg, OA 의 간격: 가림 오류가 AJ 에 얼마나 들어 있나 (δavg - AJ)
gap = {}
for m in ("TAP-Net", "PIPs", "TAPIR (Panning)"):
    gap[m] = {c: r1(v[1] - v[0]) for c, v in zip(["Kinetics", "Kubric", "DAVIS", "RGB-S"], T2[m])}
R["delta_minus_AJ_strided"] = gap

# ============================================================ 2. 논문 서술과 표의 일치
chk = {}
chk["abstract_DAVIS_gain_vs_PIPs (~20)"] = r1(T2["TAPIR (Panning)"][2][0] - T2["PIPs"][2][0])
chk["5.1_Kinetics_gain_vs_TAPNet (10.6)"] = r1(T2["TAPIR (Panning)"][0][0] - T2["TAP-Net"][0][0])
chk["intro_Kinetics_gain_vs_PIPs (~20)"] = r1(T2["TAPIR (Panning)"][0][0] - T2["PIPs"][0][0])
chk["intro_DAVIS_gain_vs_TAPNet (~20)"] = r1(T2["TAPIR (Panning)"][2][0] - T2["TAP-Net"][2][0])
chk["5.1_RGBS_gain_MOVi-E_vs_TAPNet (6.3)"] = r1(T2["TAPIR (MOVi-E)"][3][0] - T2["TAP-Net"][3][0])
chk["5.1_RGBS_gain_Panning_vs_TAPNet"] = r1(T2["TAPIR (Panning)"][3][0] - T2["TAP-Net"][3][0])
chk["T3_query_first_Kinetics_gain (~10)"] = [r1(T3["TAPIR (MOVi-E)"][0][0] - T3["TAP-Net"][0][0]), r1(T3["TAPIR (Panning)"][0][0] - T3["TAP-Net (Panning)"][0][0])]
chk["T3_query_first_DAVIS_gain (~20)"] = [r1(T3["TAPIR (MOVi-E)"][1][0] - T3["TAP-Net"][1][0]), r1(T3["TAPIR (Panning)"][1][0] - T3["TAP-Net (Panning)"][1][0])]
chk["T3_query_first_RGBS_gain (~3)"] = [r1(T3["TAPIR (MOVi-E)"][2][0] - T3["TAP-Net"][2][0]), r1(T3["TAPIR (Panning)"][2][0] - T3["TAP-Net (Panning)"][2][0])]
chk["T4_hires_gain_AJ (Kinetics, DAVIS)"] = [r1(T4["Hi-Res"][0][0] - T4["256"][0][0]), r1(T4["Hi-Res"][1][0] - T4["256"][1][0])]
chk["T4_hires_gain_OA (Kinetics, DAVIS)"] = [r1(T4["Hi-Res"][0][2] - T4["256"][0][2]), r1(T4["Hi-Res"][1][2] - T4["256"][1][2])]
chk["T8_vs_T2panning_AJ (Kin, DAV, RGBS, Kub), MOVi-E tuned"] = [r1(a - b) for a, b in zip(AJ["T8"]["tuned MOVi-E"], (57.2, 61.3, 62.7, 84.7))]
chk["T8_vs_T2panning_AJ, Panning tuned"] = [r1(a - b) for a, b in zip(AJ["T8"]["tuned Panning"], (57.2, 61.3, 62.7, 84.7))]
# 표 간 동일 행
same = {
    "T6 Full == T5 TAPIR == T7(4) == T11 Depthwise == T12(5) == T13": AJ["T6"]["Full"] == AJ["T5"]["TAPIR"] == AJ["T7"][4] == AJ["T11"]["Depthwise"] == AJ["T12"][5] == AJ["T13"]["TAPIR"],
    "T6 No Refinement == T7(0)": AJ["T6"]["No Refinement"] == AJ["T7"][0],
    "T6 No Depthwise == T11 MLP Mixer": AJ["T6"]["No Depthwise"] == AJ["T11"]["MLP Mixer"],
    "T5 TAP-Net(Panning) ~ T6 No Refinement (abs diff max)": max(abs(a - b) for a, b in zip(AJ["T5"]["TAP-Net"], AJ["T6"]["No Refinement"])),
    "T5 TAP-Net Kubric == T2 TAP-Net Kubric (재학습했는데 같은 값)": AJ["T5"]["TAP-Net"][3] == T2["TAP-Net"][1][0],
    "T3 TAPIR MOVi-E vs Panning Kinetics AJ/δ 동일": T3["TAPIR (MOVi-E)"][0][:2] == T3["TAPIR (Panning)"][0][:2],
}
chk["identical_rows"] = same
# TAP-Vid 논문 표 3의 PIPs 행 (Kinetics 35.1/54.8/77.1)과 TAPIR 표 2의 PIPs 행 (35.3/54.8/77.4)
chk["PIPs_Kinetics_TAPVid_vs_TAPIR_table2"] = {"TAP-Vid(2022) AJ/dlt/OA": [35.1, 54.8, 77.1], "TAPIR Table 2": list(T2["PIPs"][0]),
                                               "PIPs Kinetics 평가 영상 수(TAP-Vid 부록 I)": 167}
R["text_vs_table"] = chk

# ============================================================ 3. 파라미터 수 (공개 체크포인트 구조)
def lin(i, o, bias=True):
    return i * o + (o if bias else 0)


def conv(i, o, k, bias=False):
    return i * o * k * k + (o if bias else 0)


# 3.1 ResNet-18형: initial 7x7 conv(3->64, stride 2, 편향 없음), 그룹 4개 x 블록 2, 채널 (64,128,256,256), 스트라이드 (1,2,2,1), use_projection 전부 True,
# BlockV2(사전 활성), InstanceNorm(scale, offset) -> 노름 하나가 2C. 블록: norm_0(in) conv_0 norm_1 conv_1 (+ 투영 1x1)
def resnet_params(chs=(64, 128, 256, 256)):
    p = conv(3, 64, 7)
    cin = 64
    detail = {"initial_conv": p}
    for g, c in enumerate(chs):
        gp = 0
        for b in range(2):
            i = cin if b == 0 else c
            gp += conv(i, c, 3) + conv(c, c, 3) + 2 * i + 2 * c
            if b == 0:
                gp += conv(i, c, 1)          # use_projection=True 이므로 첫 블록에 shortcut_conv
        detail[f"group{g}"] = gp
        p += gp
        cin = c
    return p, detail


def mixer_params(in_dim, hid=512, blocks=12, out_dim=388, k=3):
    p = lin(in_dim, hid)
    blk = 0
    blk += hid                                   # layernorm(scale만)
    blk += (k * hid * 4 + hid * 4) + (k * hid * 4 + hid * 4)   # 깊이별 conv x2 (채널 배수 4 -> 2048, 편향 포함)
    blk += hid                                   # layernorm
    blk += lin(hid, 4 * hid) + lin(4 * hid, hid)
    p += blocks * blk + hid + lin(hid, out_dim)  # 마지막 layernorm, 출력 선형
    return p, blk


# 비용 볼륨 머리: hid1 Conv(1->16,3x3)+b, hid2 Conv(16->1)+b, hid3 Conv(16->32,3x3,s2)+b, hid4 Linear(32->16), occ_out Linear(16->2)
heads = conv(1, 16, 3, True) + conv(16, 1, 3, True) + conv(16, 32, 3, True) + lin(32, 16) + lin(16, 2)
res_p, res_detail = resnet_params()
par = {}
CKPT_BYTES = 124_348_474        # tapir_checkpoint_panning.pt, HTTP Content-Length (2026-12-28)
CKPT_BYTES_NPY = 124_307_770    # tapir_checkpoint_panning.npy
for label, nlev in (("pyramid_level=0 (공개 config·Colab: 점수 지도 2개 = stride 4, 8)", 2), ("pyramid_level=1 (클래스 기본값: 점수 지도 3개)", 3)):
    in_dim = 2 + 1 + 1 + 128 + 256 + 49 * nlev
    mp, blk = mixer_params(in_dim)
    tot = mp + res_p + heads
    par[label] = {"mixer_in_dim": in_dim, "mixer_per_block": blk, "mixer_total": mp, "resnet": res_p, "cost_volume_heads": heads, "total": tot,
                  "total_M": round(tot / 1e6, 3), "float32_MB": round(tot * 4 / 1e6, 2)}
par["resnet_detail"] = res_detail
par["checkpoint_pt_bytes"] = CKPT_BYTES
par["checkpoint_npy_bytes"] = CKPT_BYTES_NPY
par["checkpoint_float32_params_if_all_weights_M"] = round(CKPT_BYTES / 4 / 1e6, 3)
for label in list(par):
    if label.startswith("pyramid_level=0"):
        par["rel_diff_vs_pt_file_pct (pyramid_level=0)"] = round(100 * (par[label]["total"] * 4 - CKPT_BYTES) / CKPT_BYTES, 3)
        par["rel_diff_vs_npy_file_pct (pyramid_level=0)"] = round(100 * (par[label]["total"] * 4 - CKPT_BYTES_NPY) / CKPT_BYTES_NPY, 3)
par["paper_table1_params_M"] = {"TAP-Net": 2.8, "PIPs": 28.7, "TAPIR": 29.3}
par["mixer_share_of_total_pct (pyramid_level=0)"] = round(100 * par["pyramid_level=0 (공개 config·Colab: 점수 지도 2개 = stride 4, 8)"]["mixer_total"]
                                                      / par["pyramid_level=0 (공개 config·Colab: 점수 지도 2개 = stride 4, 8)"]["total"], 1)
par["cotracker3_table2_TAPIR_params_M"] = 31
R["params"] = par

# ============================================================ 4. 계산량 (질의 x 프레임 x 반복 MAC)
def conv_macs(i, o, k, hw):
    return i * o * k * k * hw


def resnet_macs(H=256, W=256, chs=(64, 128, 256, 256), strides=(1, 2, 2, 1)):
    h, w = H // 2, W // 2
    m = conv_macs(3, 64, 7, h * w)
    cin = 64
    by = {"initial_conv": m}
    for g, (c, s) in enumerate(zip(chs, strides)):
        gm = 0
        for b in range(2):
            i = cin if b == 0 else c
            st = s if b == 0 else 1
            h2, w2 = h // st, w // st
            gm += conv_macs(i, c, 3, h2 * w2) + conv_macs(c, c, 3, h2 * w2)
            if b == 0:
                gm += conv_macs(i, c, 1, h2 * w2)
            h, w = h2, w2
        by[f"group{g}"] = gm
        m += gm
        cin = c
    return m, by


def mixer_macs_per_frame(in_dim=2 + 1 + 1 + 128 + 256 + 98, hid=512, blocks=12, out_dim=388, k=3):
    blk = 2 * k * hid * 4 + hid * 4 * hid * 2   # 깊이별 conv 두 번(채널 2048) + 선형 두 번
    return in_dim * hid + blocks * blk + hid * out_dim, blk


bb, bb_detail = resnet_macs()
mx, mx_blk = mixer_macs_per_frame()
cells = (256 // 8) ** 2
init_cost_volume = cells * 256                                    # 질의 특징 256 x 격자 32x32
init_heads = cells * (1 * 16 * 9) + cells * (16 * 1 * 9) + (cells // 4) * (16 * 32 * 9)
init_total = init_cost_volume + init_heads
score_maps = 49 * (128 + 256)                                     # 7x7 패치 x (stride 4 특징 128 + stride 8 특징 256)
refine_per_iter = mx + score_maps
iters = 4
comp = {
    "backbone_MAC_per_frame_256 (질의 수와 무관)": bb, "backbone_detail": bb_detail,
    "init_cost_volume_MAC_per_query_frame": init_cost_volume, "init_heads_MAC_per_query_frame": init_heads,
    "mixer_MAC_per_query_frame_per_iter": mx, "mixer_MAC_per_block": mx_blk, "score_map_MAC_per_query_frame_per_iter": score_maps,
    "refine_MAC_per_query_frame_4iters": iters * refine_per_iter,
    "ratio_refine4_over_init": round(iters * refine_per_iter / init_total, 1),
    "breakeven_queries_backbone_equals_refine": round(bb / (iters * refine_per_iter + init_total), 1),
}
# 질의 수 Q 에 따른 프레임당 MAC 와 질의 쪽 비중
rows = {}
for Q in (1, 10, 50, 256, 1024, 4096):
    q = Q * (iters * refine_per_iter + init_total)
    rows[Q] = {"per_frame_GMAC": round((bb + q) / 1e9, 2), "query_share_pct": round(100 * q / (bb + q), 1)}
comp["per_frame_cost_by_Q"] = rows

# 고해상도: refinement_resolutions = generate_default_resolutions(full, (256,256)), 단계 수 = ceil(max log2 ratio)+1
def levels(H, W):
    return int(math.ceil(max(math.log2(H / 256), math.log2(W / 256))) + 1)


def sizes(H, W):
    n = levels(H, W)
    out = []
    for i in range(n):
        out.append((int(round((256 * (H / 256) ** (i / (n - 1))) // 8)) * 8, int(round((256 * (W / 256) ** (i / (n - 1))) // 8)) * 8))
    return out


hr = {}
for name, (H, W) in {"DAVIS 1080x1920": (1080, 1920), "Kinetics 720x1280": (720, 1280)}.items():
    sz = sizes(H, W)
    bb_sum = 0
    init_extra = 0
    for (h, w) in sz:
        m, _ = resnet_macs(h, w)
        bb_sum += m
    # 초기화 비용 볼륨은 256x256 단계에서만, 정제는 단계마다 iters 번
    n_lv = len(sz)
    hr[name] = {"levels": n_lv, "sizes": sz, "backbone_GMAC_per_frame_all_levels": round(bb_sum / 1e9, 1),
                "backbone_ratio_vs_256": round(bb_sum / bb, 1),
                "refine_GMAC_per_query_frame": round(n_lv * iters * refine_per_iter / 1e9, 3),
                "naive_cost_volume_if_full_res_init_MAC_per_query_frame": (H // 8) * (W // 8) * 256,
                "cost_volume_cells_vs_256": round((H // 8) * (W // 8) / cells, 1)}
comp["high_res"] = hr
R["compute"] = comp

# 4.3 체크포인트 파일 크기로 점수 지도 수를 가른다: 파일 >= 4 x 파라미터 (float32, 헤더·메타 오버헤드는 양수)
b0 = par["pyramid_level=0 (공개 config·Colab: 점수 지도 2개 = stride 4, 8)"]["total"] * 4
b1 = par["pyramid_level=1 (클래스 기본값: 점수 지도 3개)"]["total"] * 4
par["file_size_bound"] = {
    "4xparams level0 (점수 지도 2)": b0, "4xparams level1 (점수 지도 3)": b1,
    "npy_file_minus_level0_bytes": CKPT_BYTES_NPY - b0, "npy_file_minus_level1_bytes": CKPT_BYTES_NPY - b1,
    "pt_file_minus_level0_bytes": CKPT_BYTES - b0, "pt_file_minus_level1_bytes": CKPT_BYTES - b1,
    "reading": "level1 은 파일이 4 x 파라미터보다 작아져 불가능(오버헤드는 음수가 될 수 없음). level0 은 npy 18 KB, pt 59 KB의 양수 오버헤드로 가능.",
}

# 4.4 학습 산술 (논문 5절: 64코어 x 코어당 영상 4개 x 50,000스텝, 영상당 24프레임, 질의 256, 정제는 질의 32). 공개 구조 가정, 추정.
vid_per_step = 64 * 4
clips = vid_per_step * 50_000
fwd = 24 * bb + 256 * 24 * init_total + 32 * 24 * iters * refine_per_iter
fb = 3 * fwd                                            # 순전파 + 역전파 약 3배
R["train_arith"] = {"videos_per_step": vid_per_step, "clip_samples": clips, "passes_over_100k_panning_set": round(clips / 100_000, 1),
                    "MAC_per_clip_fwd_GMAC": round(fwd / 1e9, 1), "train_total_ExaFLOP (2*MAC*3)": round(2 * fb * clips / 1e18, 1),
                    "hours_at_100pct_of_64_TPUv3_cores_bf16_peak(61.5TF/core)": round(2 * fb * clips / (64 * 61.5e12) / 3600, 1),
                    "note": "실제 효율은 10-40%로 가정하면 수 배. 논문은 학습 시간을 적지 않았다. TSM-ResNet이 아니라 공개 ResNet 구조로 계산했다."}


# 4.2 표 9 실행 시간 적합
frames = [8, 25, 50]
pts = [10, 20, 50]
T9 = {"TAP-Net": [[0.02, 0.02, 0.02], [0.05, 0.05, 0.05], [0.09, 0.09, 0.09]],
      "PIPs": [[1.3, 2.4, 6.2], [3.4, 7.2, 17.9], [6.9, 14.0, 34.5]],
      "TAPIR": [[0.08, 0.08, 0.09], [0.12, 0.13, 0.15], [0.20, 0.21, 0.25]]}


def lstsq(X, y):
    # 정규방정식 (3x3) 을 손으로 푼다
    n = len(X[0])
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) for j in range(n)] for i in range(n)]
    b = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        b[c], b[piv] = b[piv], b[c]
        for r in range(n):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * v for a, v in zip(A[r], A[c])]
                b[r] -= f * b[c]
    return [b[i] / A[i][i] for i in range(n)]


tfit = {}
for m, tab in T9.items():
    if m == "PIPs":
        continue          # PIPs는 시간이 점x프레임에 정비례라 f와 f*p 열이 거의 공선이므로 적합하지 않고 격자 값을 직접 본다
    X, y = [], []
    for fi, f in enumerate(frames):
        for pi, p in enumerate(pts):
            X.append([1.0, f, f * p])
            y.append(tab[fi][pi])
    a, bf, c = lstsq(X, y)
    res = max(abs(a + bf * x[1] + c * x[2] - yy) for x, yy in zip(X, y))
    tfit[m] = {"fixed_s": round(a, 4), "per_frame_ms": round(bf * 1e3, 3), "per_point_frame_us": round(c * 1e6, 2), "max_abs_residual_s": round(res, 3)}
pp = {m: [[round(T9[m][fi][pi] / (frames[fi] * pts[pi]) * 1e3, 3) for pi in range(3)] for fi in range(3)] for m in ("PIPs",)}
tfit["PIPs_ms_per_point_frame_grid"] = pp["PIPs"]
tfit["TAPIR_fps_50frames_50pts_from_table9"] = round(50 / 0.25, 0)
tfit["TAPIR_point_frames_per_s_50x50"] = round(50 * 50 / 0.25, 0)
tfit["TAPIR_text_claim_fps (0.3 s, 50 frames)"] = round(50 / 0.3, 0)
tfit["speedup_PIPs_over_TAPIR_50x50"] = round(34.5 / 0.25, 0)
tfit["PIPs_chaining_Kinetics_days (30 min x videos)"] = {"1189 videos": round(0.5 * 1189 / 24, 1), "1144 videos": round(0.5 * 1144 / 24, 1)}
# 계산량 모형과 비교: 50프레임 x 50점 MAC 와 암시된 처리율
tot_mac = 50 * (bb + 50 * (iters * refine_per_iter + init_total))
tfit["implied_TFLOPs_for_0.25s_50x50 (공개 구조 가정)"] = round(2 * tot_mac / 0.25 / 1e12, 2)
tfit["cotracker3_table2_TAPIR_us_per_frame_per_point"] = 293

# 4.5 표 9 적합 계수와 MAC 모형의 교차 검산: 프레임 계수(백본) 대 점-프레임 계수(질의)
fr = tfit["TAPIR"]["per_frame_ms"] * 1e-3
pq = tfit["TAPIR"]["per_point_frame_us"] * 1e-6
tfit["cross_check_MAC_model"] = {
    "fit_ratio_per_frame_over_per_point_frame": round(fr / pq, 1),
    "mac_ratio_backbone_over_query": round(bb / (iters * refine_per_iter + init_total), 1),
    "implied_TFLOPs_from_frame_term": round(2 * bb / fr / 1e12, 1),
    "implied_TFLOPs_from_point_term": round(2 * (iters * refine_per_iter + init_total) / pq / 1e12, 1),
    "note": "두 항이 같은 처리율(약 7-8 TFLOP/s)을 암시하면 MAC 모형의 비율이 표 9와 맞는다. V100 fp32 최대 15.7 TFLOP/s의 절반 정도."}

# 4.6 AJ가 기권(가림으로 출력)을 보상하는 조건. 한 문턱의 J = N/D. 이 점을 '보임'으로 내면 N += q, D += 1 + (1-q)  (q = 문턱 안일 확률),
# '가림'으로 내면 D += 1 (gt_positives만). 보임이 낫다 <=> q > N/(D+N+1).  전수 격자로 항등식을 확인한다.
from fractions import Fraction as Fr
bad_gate = 0
cnt = 0
for D in range(2, 40):
    for Nn in range(0, D + 1):
        for qn in range(0, 21):
            q = Fr(qn, 20)
            N_ = Fr(Nn)
            vis = (N_ + q) / (D + 2 - q)
            abst = N_ / (D + 1)
            direct = vis > abst
            closed = q > N_ / (D + Nn + 1)
            cnt += 1
            bad_gate += (direct != closed)
R["abstain_rule"] = {"grid_cases": cnt, "mismatch": bad_gate, "formula": "보임이 낫다 <=> q > N/(N+D+1) (대략 J/(1+J))",
                     "q_star_at_J": {str(J): round(J / (1 + J), 3) for J in (0.4, 0.6, 0.613, 0.8)},
                     "TAPIR_rule": "(1-u)(1-o) > 0.5 (논문 3.1)", "note": "AJ 61 부근에서 문턱별 최적 게이트는 약 0.38이고 TAPIR 규칙의 0.5는 그보다 보수적이다. 확률이 보정돼 있다고 가정한 비교이며 실측은 없다."}

R["runtime_table9"] = tfit

# ============================================================ 5. 표본 수와 표본 오차 민감도
N = {"DAVIS": 30, "RGB-S": 50, "Kinetics (논문 1,189 / CoTracker 계열 1,144)": 1189, "Kinetics 공개 판": 1144, "Kubric val": 799, "PIPs Kinetics": 167}
tracks = {"DAVIS": round(30 * 21.7), "RGB-S": 50 * 30, "Kinetics": round(1189 * 26.3)}
R["sample_sizes"] = {"videos": N, "tracks_approx (TAP-Vid 표 2)": tracks,
                     "metric_unit": "공식 평가 코드는 영상마다 (점 x 프레임)을 합쳐 지표를 내고 영상 평균을 낸다. 독립 단위는 영상이다.",
                     "queries_note": "strided는 5프레임마다 보이는 모든 트랙을 질의로 쓰므로 영상당 질의는 트랙 수의 약 (프레임수/5)배이고 같은 트랙에서 나온 질의들은 독립이 아니다."}
sig = (8, 12, 16)
mdd = {d: {s: r1(2.8 * s / math.sqrt(n)) for s in sig} for d, n in (("DAVIS", 30), ("RGB-S", 50), ("Kinetics", 1189), ("Kubric val", 799))}
R["min_detectable_diff_AJ (양측 5%, 검정력 80%, 2.8*sigma_d/sqrt(n))"] = mdd


def z(diff, n, s):
    return round(diff / (s / math.sqrt(n)), 1)


claims = [
    ("DAVIS TAPIR(Panning) vs PIPs strided", 19.3, 30), ("DAVIS TAPIR vs TAP-Net strided (Panning)", 22.9, 30),
    ("Kinetics TAPIR vs TAP-Net strided", 10.6, 1189), ("RGB-S TAPIR(Panning) vs TAP-Net strided", 2.8, 50),
    ("RGB-S TAPIR(MOVi-E) vs TAP-Net strided", 6.3, 50), ("DAVIS Panning vs MOVi-E 학습 (TAPIR)", 1.5, 30),
    ("RGB-S Panning vs MOVi-E 학습 (TAPIR)", -3.5, 50), ("DAVIS 고해상도 vs 256", 4.4, 30), ("Kinetics 고해상도 vs 256", 2.8, 1189),
    ("표 6 DAVIS 불확실성 제거 -2.7", -2.7, 30), ("표 6 RGB-S 불확실성 제거 -1.2", -1.2, 50), ("표 6 DAVIS TAP-Net 초기화 제거 -2.0", -2.0, 30),
    ("표 6 RGB-S TAP-Net 초기화 제거 -2.4", -2.4, 50), ("표 11 DAVIS Conv1D vs Depthwise -0.4", -0.4, 30), ("표 7 DAVIS 5회 vs 4회 +0.3", 0.3, 30),
    ("표 8 DAVIS 공개 판 vs 논문 판 +1.6", 1.6, 30), ("표 8 RGB-S 공개 판(MOVi-E) vs 논문 판(Panning) +10.6", 10.6, 50),
]
zt = []
for name, d, n in claims:
    zt.append({"claim": name, "diff": d, "n_videos": n, **{f"z@sigma_d={s}": z(d, n, s) for s in sig}})
R["z_sensitivity"] = zt

# 경험적 소음 바닥: 거의 같은 설정끼리의 AJ 차이(표 12 피라미드 단계, 표 7 반복 3-5, 표 10 RNN)
def spread(d, keys):
    out = {}
    for ci, c in enumerate(("Kinetics", "DAVIS", "RGB-S", "Kubric")):
        v = [d[k][ci] for k in keys]
        mu = sum(v) / len(v)
        sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
        out[c] = {"range": r1(max(v) - min(v)), "sd": r2(sd)}
    return out


R["noise_floor_near_identical_configs"] = {
    "T12 pyramid 5,4,3,2": spread(AJ["T12"], [5, 4, 3, 2]),
    "T7 iterations 3,4,5": spread(AJ["T7"], [3, 4, 5]),
    "T10 TAPIR, +RNN, +RNN gating": spread(AJ["T10"], list(AJ["T10"].keys())),
    "T11 Conv1D vs Depthwise": {c: r1(abs(AJ["T11"]["Conv1D"][i] - AJ["T11"]["Depthwise"][i])) for i, c in enumerate(("Kinetics", "DAVIS", "RGB-S", "Kubric"))},
}
# 표 7: 반복 횟수에 따른 RGB-S 비단조
r = [AJ["T7"][i][2] for i in range(7)]
R["T7_RGBS_sequence"] = {"AJ": r, "adjacent_diffs": [r1(r[i + 1] - r[i]) for i in range(6)]}
# 표 6 효과 크기를 소음 바닥(SD 최댓값)으로 나눈 배수
sd_floor = {c: max(v[c]["sd"] for k, v in R["noise_floor_near_identical_configs"].items() if k.startswith(("T12", "T7"))) for c in ("Kinetics", "DAVIS", "RGB-S", "Kubric")}
eff = {}
for k, v in AJ["T6"].items():
    if k == "Full":
        continue
    eff[k] = {c: {"delta": r1(v[i] - AJ["T6"]["Full"][i]), "x_noise_sd": round(abs(v[i] - AJ["T6"]["Full"][i]) / sd_floor[c], 1)} for i, c in enumerate(("Kinetics", "DAVIS", "RGB-S", "Kubric"))}
R["T6_effect_over_noise_floor"] = {"noise_sd_floor (T12,T7 중 최대)": sd_floor, "effects": eff}

# DAVIS 로 모델을 고른 선택 편향의 상한: 후보 구성들 사이 DAVIS AJ 범위
dv = [AJ["T12"][k][1] for k in AJ["T12"]] + [AJ["T7"][k][1] for k in (3, 4, 5)] + [AJ["T10"][k][1] for k in AJ["T10"]]
R["DAVIS_selection_bias_bound"] = {"candidate_DAVIS_AJ_range_among_near_identical": r1(max(dv) - min(dv)), "note": "논문 3.3: 최고 모델을 주로 DAVIS를 보고 골랐다. 근접 구성 사이 범위가 선택 편향의 대략적 상한이다."}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("ok", OUT)
