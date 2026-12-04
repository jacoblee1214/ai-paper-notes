"""우리가 그리는 그래프 3개. table_check_results.json을 읽는다. 실행(analysis/에서): python3 -I plot_figures.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open("table_check_results.json"))
os.makedirs("../publish/blog/images", exist_ok=True)
os.makedirs("../report/figures", exist_ok=True)
def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# 1) DA-2K 정확도와 Wilson 95% 구간 (순진한 구간, 군집 rho=1 구간)
ci = R["da2k_model_ci"]; names = list(ci)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for i, m in enumerate(names):
    lo, hi = ci[m]["wilson95_pct"]; lo2, hi2 = ci[m]["wilson95_pct_rho1.0"]
    ax.plot([lo2, hi2], [i, i], color="#c9d3e3", lw=7, solid_capstyle="butt", label="군집 상한(rho=1)" if i == 0 else None)
    ax.plot([lo, hi], [i, i], color="#2b5aa8", lw=3, label="Wilson 95% (2,068쌍 독립 가정)" if i == 0 else None)
    ax.plot(ci[m]["acc"], i, "o", color="k", ms=4)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlabel("DA-2K 정확도 (%)"); ax.set_title("DA-2K 모델별 정확도의 표본 오차 (표 3 값, 쌍 수 2,068)", fontsize=10)
ax.legend(fontsize=7, loc="lower left"); ax.grid(axis="x", alpha=.3)
save(fig, "own_da2k_ci")

# 2) 표 2: V2 - V1 AbsRel 상대 변화(%)
t = R["table2_v2_minus_v1"]; bench = ["KITTI", "NYU", "Sintel", "ETH3D", "DIODE"]
fig, ax = plt.subplots(figsize=(6.2, 3.4)); w = 0.26
for j, (s, c) in enumerate(zip("SBL", ["#9db7e0", "#5d86c9", "#2b5aa8"])):
    ax.bar([i + (j - 1) * w for i in range(5)], [t[f"{s}/{b}"]["rel_pct"] for b in bench], w, color=c, label=f"ViT-{s}")
ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(bench)
ax.set_ylabel("AbsRel 상대 변화 (%), 양수 = V2가 나쁨"); ax.legend(fontsize=8)
ax.set_title("표 2: Depth Anything V2 대 V1 (같은 크기끼리)", fontsize=10); ax.grid(axis="y", alpha=.3)
save(fig, "own_table2_diff")

# 3) 파이프라인 규모(로그축): 합성 라벨, 의사 라벨 이미지, 교사·학생이 본 표본
d = R["data_arithmetic"]
items = [("합성 라벨 이미지(5개 세트, 합)", d["synthetic_sum"]), ("교사가 본 표본(64x160K)", d["teacher_samples_seen"]),
         ("의사 라벨 실사진(8개 세트, 합)", d["pseudo_sum"]), ("학생이 본 표본(192x480K)", d["student_samples_seen"])]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.barh([a for a, _ in items], [b for _, b in items], color=["#d98c3f", "#e8b98a", "#2b5aa8", "#8fa9d6"]); ax.set_xscale("log")
for i, (_, b) in enumerate(items): ax.text(b * 1.15, i, f"{b:,.0f}", va="center", fontsize=8)
ax.set_xlim(1e5, 1e10); ax.invert_yaxis(); ax.set_xlabel("이미지 또는 표본 수 (로그)")
ax.set_title("V2 파이프라인의 데이터 규모 (표 7, 7.1절 산술)", fontsize=10)
save(fig, "own_pipeline_scale")
print("figures saved")
