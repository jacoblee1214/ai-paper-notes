"""그래프 세 장(우리가 그림, 논문 그림은 쓰지 않음). 입력: recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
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
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b"

# 1. 오류율 정의별 구간
keys = [("N (유효 클래스 없음)", "N: 유효 클래스 없음"), ("오답 정의 B: S-+M- (N 제외, 분모 48114)", "S-+M-: 원 라벨 틀림 (분모 48,114)"),
        ("오답 정의 A: N+S-+M- (논문의 ~12%)", "N+S-+M-: 논문의 ~12%"), ("M+ (다중, 원 라벨 포함)", "M+: 맞지만 불완전"),
        ("M 전체(다중 라벨)", "M: 다중 라벨 전체"), ("어느 쪽이든 원 라벨이 단독 정답이 아님 (N+S-+M-+M+)", "원 라벨이 단독 정답이 아님")]
fig, ax = plt.subplots(figsize=(7.6, 3.4))
deff = rc["real_class_cluster"]["deff"]
for i, (k, lab) in enumerate(keys):
    d = rc["fig4_counts"][k]; p = d.get("pct", d.get("pct_of_50000")); lo, hi = d["wilson95"]
    h = (hi - lo) / 2 * deff ** 0.5
    ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="o", color=BLUE, capsize=3, zorder=3)
    ax.errorbar(p, i, xerr=h, fmt="none", ecolor=ORG, capsize=0, lw=5, alpha=0.45, zorder=2)
    ax.text(p, i - 0.32, f"{p:.1f}%", ha="center", fontsize=7.5)
ax.set_yticks(range(len(keys))); ax.set_yticklabels([l for _, l in keys], fontsize=8)
ax.set_xlabel("% (파랑: Wilson 95%, 주황 굵은 선: 클래스 군집 DEFF 7.3 가정)", fontsize=8)
ax.set_title("ReImageNet 오류율을 정의별로 (Fig. 4 개수 재계산)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_error_defs.png"), dpi=170); plt.close(fig)

# 2. 순위 기울기 그림
r = rc["rank"]; mods = list(r["ImGT_rank"])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for m in mods:
    a, b = r["ImGT_rank"][m], r["ReGT_rank"][m]
    ch = a != b
    ax.plot([0, 1], [a, b], color=RED if ch else GREY, lw=2 if ch else 1.2, marker="o")
    ax.text(-0.04, a, f"{m}", ha="right", va="center", fontsize=8)
    ax.text(1.04, b, f"{m}", ha="left", va="center", fontsize=8)
ax.set_xlim(-0.55, 1.55); ax.set_ylim(10.6, 0.4); ax.set_xticks([0, 1]); ax.set_xticklabels(["원 라벨(ImGT)", "재주석(ReGT)"])
ax.set_yticks(range(1, 11)); ax.set_ylabel("순위 (표 1의 10개 모델)")
ax.set_title(f"순위 변화: 켄달 τ {r['kendall_tau']}, 스피어먼 ρ {r['spearman_rho']}, 불일치 쌍 4/45", fontsize=9)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_rank_slope.png"), dpi=170); plt.close(fig)

# 3. 이득과 c 하한, N 이미지 일치
t1 = rc["table1"]; names = list(t1)
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.6))
axs[0].bar(range(10), [t1[m]["delta_calc"] for m in names], color=BLUE)
axs[0].set_xticks(range(10)); axs[0].set_xticklabels(names, rotation=60, ha="right", fontsize=7.5)
axs[0].set_ylabel("ReGT - ImGT 정확도 (%p)"); axs[0].set_title("모델별 이득 (표 1)", fontsize=9)
axs[1].bar(range(10), [t1[m]["c_lb_pct_of_minus_sets"] for m in names], color=ORG)
axs[1].set_xticks(range(10)); axs[1].set_xticklabels(names, rotation=60, ha="right", fontsize=7.5)
axs[1].set_ylabel("%"); axs[1].set_title("S-·M- 이미지 중 틀린 원 라벨을 그대로 맞힌 비율의 하한", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_gain_noise.png"), dpi=170); plt.close(fig)
print("ok")
