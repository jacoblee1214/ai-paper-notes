"""우리가 그리는 그래프 5장. arch_cost_results.json, table_check_results.json, ray_recovery_results.json 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
A = json.load(open("arch_cost_results.json"))
T = json.load(open("table_check_results.json"))
RR = json.load(open("ray_recovery_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GREY = "#1f5fae", "#c0504d", "#999999"


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 모델별 파라미터: 구성과 보고된 값
names = ["DA3-Small", "DA3-Base", "DA3-Large", "DA3-Giant"]
comp = [("backbone", "백본", BLUE), ("dual_dpt", "Dual-DPT", "#4f81bd"), ("cam_enc", "카메라 인코더(표 8에 없음)", RED), ("cam_dec", "카메라 디코더", "#e0a0a0")]
fig, ax = plt.subplots(figsize=(6.6, 3.5))
bottom = [0] * 4
for key, lab, c in comp:
    v = [A["models"][n][key] / 1e6 for n in names]
    ax.bar(range(4), v, bottom=bottom, label=lab, color=c, width=0.5)
    bottom = [b + x for b, x in zip(bottom, v)]
for i, n in enumerate(names):
    m = A["models"][n]
    ax.text(i, bottom[i] + 20, f"합 {bottom[i]:.0f}M\n표2 {m['paper_table2_params']/1e6:.0f}M", ha="center", fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels([n.replace("DA3-", "") for n in names])
ax.set_ylabel("파라미터 (M, GS 헤드 제외)"); ax.set_ylim(0, 1700); ax.legend(fontsize=6.5, loc="upper left")
ax.set_title("닫힌 식 파라미터와 논문 표 2의 값 (Giant는 표 2가 약 17% 작음)", fontsize=8)
save(fig, "own_params")

# 2) Giant 대 VGGT 상대 개선(%) 20칸과 정의별 평균
hv = T["headline_claims"]
pose = hv["pose_vs_VGGT"]["per_cell_pct"]
rec = hv["recon_vs_VGGT"]["per_cell_pct"]
labs = ["HiRoom", "ETH3D", "DTU", "7Scenes", "ScanNet++"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
for ax, vals, ttl, sub in ((a1, pose, "자세 (AUC3, AUC30)", ("AUC3", "AUC30")), (a2, rec, "재구성 (w/o pose, w/ pose)", ("w/o", "w/"))):
    for i in range(5):
        ax.bar(i - 0.2, vals[2 * i], 0.38, color=BLUE, label=sub[0] if i == 0 else None)
        ax.bar(i + 0.2, vals[2 * i + 1], 0.38, color=RED, label=sub[1] if i == 0 else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=6.5, rotation=20)
    ax.set_title(ttl, fontsize=8); ax.legend(fontsize=6.5)
a1.set_ylabel("DA3-Giant의 VGGT 대비 상대 개선 (%)")
fig.suptitle("논문 표 2, 3에서 우리가 계산한 칸별 격차 (DTU 재구성은 Chamfer 감소율)", fontsize=8)
save(fig, "own_headline_cells")

# 3) 단안 δ1: DA3 - DA2 (칸별)와 ETH3D 의존
d = T["table4"]["DA3_minus_DA2_per_dataset"]
ds = ["KITTI", "NYU", "Sintel", "ETH3D", "DIODE"]
fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.bar(range(5), d, color=[BLUE if v >= 0 else RED for v in d], width=0.55)
for i, v in enumerate(d):
    ax.text(i, v + (0.3 if v >= 0 else -0.9), f"{v:+.1f}", ha="center", fontsize=7)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(ds)
ax.set_ylabel("δ1 (DA3 - DA2, 점)")
m, m2 = T["table4"]["mean_delta1"], T["table4"]["mean_delta1_without_ETH3D"]
ax.set_title(f"표 4 평균 DA3 {m['DA3']} 대 DA2 {m['DA2']}; ETH3D 제외 {m2['DA3']} 대 {m2['DA2']}", fontsize=8)
ax.text(1.5, 6.0, "DA2 Sintel 77.2는 DA2 논문 75.2와 다름", ha="center", fontsize=7, color=GREY)
save(fig, "own_mono_gap")

# 4) 광선 복원: 논문 문장 그대로 대 QR 분해, 잡음 민감도
ns = RR["noise_sensitivity_corrected_QR"]
xs = [float(k) for k in ns if float(k) > 0]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
vals = [RR["paper_literal_RQ(H*)"]["K_rel_err"], RR["corrected_QR(H*)"]["K_rel_err"] + 1e-16]
a1.bar([0, 1], vals, color=[RED, BLUE], width=0.5)
a1.set_yscale("log"); a1.set_xticks([0, 1]); a1.set_xticklabels(["논문 문장대로\n(H = K R, RQ)", "QR 분해\n(H = R K⁻¹)"], fontsize=7)
a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}")); a1.yaxis.set_minor_formatter(NullFormatter())
for xi, vv in zip((0, 1), vals):
    a1.text(xi, vv * 1.6, f"{vv:.1e}", ha="center", fontsize=7)
a1.set_ylabel("K 상대 오차 (잡음 없음)"); a1.set_title("같은 광선 지도, 분해 방식만 다름", fontsize=8)
a2.loglog(xs, [ns[str(x)]["R_angle_deg_mean"] for x in xs], "o-", color=BLUE, label="회전 오차 (도)")
a2.loglog(xs, [ns[str(x)]["K_rel_err_mean"] for x in xs], "s--", color=RED, label="K 상대 오차")
a2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a2.xaxis.set_minor_formatter(NullFormatter()); a2.yaxis.set_minor_formatter(NullFormatter())
a2.set_xlabel("광선 방향 상대 잡음 s"); a2.legend(fontsize=7); a2.set_title("3,072개 광선 DLT의 잡음 민감도", fontsize=8)
save(fig, "own_ray_recovery")

# 5) σ_d 가정별 z (DA3-Giant 대 VGGT)
S = T["sensitivity_summary_giant_vs_vggt"]
cells = [c[0] for c in S["optimistic_sd_low"]["cells"]]
fig, ax = plt.subplots(figsize=(7.6, 3.4))
for lab, key, c, off in (("σ_d 낮음", "optimistic_sd_low", BLUE, -0.25), ("중간", "middle", "#4f81bd", 0.0), ("높음", "conservative_sd_high", RED, 0.25)):
    z = [x[1] for x in S[key]["cells"]]
    ax.bar([i + off for i in range(20)], z, 0.24, color=c, label=f"{lab} ({S[key]['cells_z_ge_2']}/20칸 z≥2)")
ax.axhline(2, color="k", lw=0.8, ls=":")
ax.axhline(0, color="k", lw=0.5)
ax.set_xticks(range(20)); ax.set_xticklabels([c.replace("recon ", "R ") for c in cells], rotation=70, fontsize=5.5)
ax.set_ylabel("z = Δ / (σ_d/√n)"); ax.legend(fontsize=6.5)
ax.set_title("DA3-Giant 대 VGGT: 가정한 장면별 차이 표준편차에 따른 z (점선 z = 2)", fontsize=8)
save(fig, "own_sensitivity")
print("ok")
