"""우리가 그리는 그래프 4장. recompute_results.json 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
O = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"
def save(fig, n): fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# 1) 표 3 100칸의 Delta, 짝지은 불일치 범위로 본 Holm 판정
SYS = ["AutoGen", "MAD", "MapCoder", "EvoMAC", "Mini-SE"]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
import random
random.seed(1)
for i, s in enumerate(SYS):
    for c in [c for c in O["t3_cells"] if c["system"] == s]:
        col = GREEN if c["holm_worst"] else (ORANGE if c["holm_best"] else GREY)
        ax.plot(i + random.uniform(-0.18, 0.18), c["delta"], "o", color=col, alpha=0.85, ms=5)
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(SYS); ax.set_ylabel("Δpass@1 (%p, 논문 표 3)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", color=GREEN, ls="", label="불일치가 최대여도 Holm 유의 (49칸)"),
                   Line2D([], [], marker="o", color=ORANGE, ls="", label="불일치가 최소일 때만 Holm 유의 (43칸)"),
                   Line2D([], [], marker="o", color=GREY, ls="", label="최선의 경우에도 유의하지 않음 (8칸)")], fontsize=8, loc="upper right")
ax.set_title("표 3의 100칸: 칸당 복원 n과 짝지은 McNemar의 가능한 범위 (우리 계산)", fontsize=10)
save(fig, "own_table3_cells")

# 2) 표 7 단일 구성 칸과 영점 대조(느린 응답 5초)의 범위
R = O["t7_rows"]; names = ["AutoGen", "MAD", "MapCoder", "EvoMAC", "Mini-SE"]
single = [k for k in R if k.split("|")[0] in ("Error", "Timeout", "Empty", "Truncate", "Corrupt", "Schema", "1st", "2nd", "3rd", "API degradation", "Content filter", "Max tokens", "Proxy HTML", "Slow response", "Stale cache", "Stale data", "Wrong entity")]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.axhspan(-9.52, 9.52, color=GREY, alpha=0.18, label="영점 대조 범위 ±9.52 (순 2과제, n≈21)")
for i, s in enumerate(names):
    for k in single:
        v = R[k][i]
        if v is None: continue
        mark = ("D", RED, 7) if k == "Slow response" else ("o", BLUE, 4)
        ax.plot(i + random.uniform(-0.2, 0.2), v, mark[0], color=mark[1], ms=mark[2], alpha=0.8)
ax.plot([], [], "D", color=RED, label="느린 응답(지연만, 영점 대조)"); ax.plot([], [], "o", color=BLUE, label="그 밖의 단일 구성 칸")
ax.set_xticks(range(5)); ax.set_xticklabels(names); ax.set_ylabel("Δpass@1 (%p, 논문 표 7, Claude)")
ax.legend(fontsize=8, loc="upper left"); ax.set_title("표 7: 구성별 칸 중 54/99칸이 영점 대조 범위 안 (우리 계산)", fontsize=10)
save(fig, "own_null_control")

# 3) 표 6 실패 양상과 기준선 실패 몫의 상한
T6 = {"AutoGen": (1.44, 32.85, 65.71), "MAD": (8.70, 61.12, 30.19), "MapCoder": (4.69, 73.49, 21.82), "EvoMAC": (11.85, 48.29, 39.86), "Mini-SE": (13.81, 25.10, 61.09)}
H = O["t6_baseline_failure_share_claude"]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
for i, (s, v) in enumerate(T6.items()):
    ax.barh(i, v[0], color=GREY); ax.barh(i, v[1], left=v[0], color=BLUE); ax.barh(i, v[2], left=v[0] + v[1], color=RED)
    ax.text(v[0] + v[1] + v[2] / 2, i, f"{v[2]:.1f}", color="white", ha="center", va="center", fontsize=8)
    ax.text(v[0] + v[1] / 2, i, f"{v[1]:.1f}", color="white", ha="center", va="center", fontsize=8)
    if s in H:
        ax.text(101, i, f"기준선에서도 실패한 몫 ≤ {100*H[s]['share_baseline_failed_hi']:.0f}%", va="center", fontsize=7.5)
ax.set_yticks(range(5)); ax.set_yticklabels(list(T6)); ax.invert_yaxis(); ax.set_xlim(0, 135); ax.set_xlabel("주입 하 실패 과제 중 비율 (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREY, label="중단"), Patch(color=BLUE, label="보고"), Patch(color=RED, label="침묵")], fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
save(fig, "own_table6_modes")

# 4) 표 9 유형별 정확도와 복원 n
n9 = O["t9_first_solution"]["n"]
T9 = {"Error": (47.57, 47.57), "Timeout": (91.04, 87.31), "Empty": (96.74, 77.17), "Truncate": (4.3, 34.41), "Corrupt": (13.64, 6.36), "Schema": (52.46, 27.05)}
fig, ax = plt.subplots(figsize=(7.6, 3.9))
w = 0.38
for i, (t, (r, l)) in enumerate(T9.items()):
    n = n9[t]
    for dx, v, col in ((-w / 2, r, BLUE), (w / 2, l, ORANGE)):
        lo, hi = wilson(round(v * n / 100), n)
        ax.bar(i + dx, v, w, color=col); ax.plot([i + dx, i + dx], [lo, hi], color="black", lw=1)
    ax.text(i, -9, f"n={n}", ha="center", fontsize=8)
ax.axhline(20.49, color=GREY, ls="--", lw=0.9); ax.set_xticks(range(6)); ax.set_xticklabels(list(T9)); ax.set_ylim(-12, 108); ax.set_ylabel("유형 정확도 (%)")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color=BLUE, label="규칙 기반"), Patch(color=ORANGE, label="LLM 기반"), Line2D([], [], color=GREY, ls="--", label="최빈 유형 상수 20.5%")], fontsize=8, loc="upper right")
ax.set_title("표 9 유형별 정확도(Wilson 95%, 복원 n=654 합)", fontsize=10)
save(fig, "own_table9_types")
print("ok")
