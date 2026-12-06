"""그래프 네 장(우리가 다시 그림, 논문 그림은 쓰지 않음). 입력: recompute.py의 표 전사값(import), fig3_results.json, fig67_se_results.json
실행: 저장소 루트에서  python3 -I mr_dre/analysis/plot_figures.py  -> mr_dre/report/figures/own_*.png"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "report", "figures"); os.makedirs(OUT, exist_ok=True)

# 표 2 값은 recompute.py와 같은 전사(중복을 피하려고 그 파일을 실행하지 않고 필요한 부분만 다시 적음)
AG = ["OpenAI DR", "Sonar DR", "LC ODR", "Tongyi DR", "DR Tulu"]
NQ = (101, 100, 65)
DCOV = {"Reflect": [(-1.5, -0.8, -3.9), (-5.2, -7.3, -5.2), (3.2, 3.8, 3.8), (-0.3, 0.2, -0.7), (-0.7, -0.7, -0.1)],
        "Content1": [(-6.6, -2.0, -9.1), (-11.5, -8.3, -10.4), (-11.5, -5.3, -8.7), (-9.2, -0.9, -5.0), (-2.7, 2.5, 1.0)],
        "Format": [(-2.2, -3.6, -3.9), (-16.2, -13.9, -13.4), (-5.8, -3.5, -9.9), (-6.7, -5.8, -9.8), (-1.0, -2.2, -3.1)]}
BRK = {"Reflect": [14.9, 20.5, 8.5, 9.9, 11.4], "Content1": [29.7, 34.3, 38.6, 31.5, 23.5], "Format": [14.8, 27.8, 23.9, 23.2, 14.0]}
SET_COL = {"Reflect": "#7d8a99", "Content1": "#1f5fae", "Format": "#e08a3c"}
SET_LAB = {"Reflect": "Reflect (진단 없음)", "Content1": "Content1 (표적 1개 피드백)", "Format": "Format (서식 피드백)"}
wm = lambda v: sum(a * b for a, b in zip(v, NQ)) / sum(NQ)

# 1 Cov 변화: 설정별, 0 = 아무것도 안 바꾸기
fig, ax = plt.subplots(figsize=(7.2, 4.0)); w = 0.26
for j, s in enumerate(DCOV):
    ys = [wm(v) for v in DCOV[s]]
    ax.bar([i + (j - 1) * w for i in range(5)], ys, w, color=SET_COL[s], label=SET_LAB[s])
    for i, y in enumerate(ys): ax.text(i + (j - 1) * w, y + (0.4 if y >= 0 else -1.2), f"{y:.1f}", ha="center", fontsize=6.5)
ax.axhline(0, color="#222", lw=1); ax.text(4.55, 0.4, "아무것도\n안 바꾸기", fontsize=7, color="#222", ha="right", va="bottom")
ax.set_xticks(range(5)); ax.set_xticklabels(AG, fontsize=8); ax.set_ylabel("2회차 Cov 변화 (%p, 문항 수 가중, 표 2)")
ax.set_ylim(-16.5, 5); ax.set_title("2회차 Cov 변화: 15칸 중 13칸이 음수, Content1이 Reflect보다 낮은 에이전트 4/5", fontsize=8.5)
ax.legend(fontsize=7, frameon=False, loc="lower left"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_cov_change.png"), dpi=150); plt.close(fig)

# 2 Brk: 설정별, 보수적 95% 구간(문항 단위 값이 [0,1]이면 SE <= sqrt(p(1-p)/n), n=266)
fig, ax = plt.subplots(figsize=(7.2, 4.0))
for j, s in enumerate(BRK):
    ys = BRK[s]; err = [1.96 * math.sqrt(p / 100 * (1 - p / 100) / 266) * 100 for p in ys]
    ax.bar([i + (j - 1) * w for i in range(5)], ys, w, yerr=err, capsize=2, color=SET_COL[s], label=SET_LAB[s], error_kw=dict(lw=0.8))
ax.set_xticks(range(5)); ax.set_xticklabels(AG, fontsize=8); ax.set_ylabel("Break rate (%)")
ax.set_title("Content1의 Break는 같은 1회차 보고서에서 Reflect보다 12–30%p 높다 (막대 = 보수적 95% 구간)", fontsize=8.5)
ax.legend(fontsize=7, frameon=False, loc="upper right"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_break_rate.png"), dpi=150); plt.close(fig)

# 3 4회차 Cov: 실제 대 oracle, Reflect, 오차 막대(그림 7·6의 표준오차)
se = json.load(open(os.path.join(HERE, "fig67_se_results.json")))
fig, axs = plt.subplots(1, 5, figsize=(10.2, 3.1), sharey=True)
for ax, a in zip(axs, AG):
    f7 = se["fig7_content1"][a]["bars_by_x"]; xs = sorted(f7, key=int)
    t1 = f7[xs[0]][0]
    act = [t1["value"]] + [sorted(f7[x], key=lambda r: -r["value"])[1]["value"] for x in xs[1:]]
    ase = [t1["se_pp"]] + [sorted(f7[x], key=lambda r: -r["value"])[1]["se_pp"] for x in xs[1:]]
    ora = [t1["value"]] + [sorted(f7[x], key=lambda r: -r["value"])[0]["value"] for x in xs[1:]]
    f6 = se["fig6_reflect"][a]["bars_by_x"]; ref = [f6[x][0]["value"] for x in sorted(f6, key=int)]
    ax.errorbar([1, 2, 3, 4], act, yerr=ase, color="#1f5fae", marker="o", ms=3, lw=1.2, capsize=2, label="Content1 실제")
    ax.plot([1, 2, 3, 4], ora, color="#1f5fae", ls="--", lw=1, label="oracle(완벽 반영, 파손 0)")
    ax.plot([1, 2, 3, 4], ref, color="#7d8a99", marker="s", ms=3, lw=1, label="Reflect")
    ax.axhline(t1["value"], color="#222", lw=0.7, ls=":")
    ax.set_title(a, fontsize=8); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("회차", fontsize=7)
axs[0].set_ylabel("Cov (%, Core Set 75문항)"); axs[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.suptitle("그림 3·6·7의 값과 오차 막대를 PDF 벡터에서 읽어 다시 그림 (점선 가로선 = 1회차 값 = 아무것도 안 바꾸기)", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_multiturn.png"), dpi=150); plt.close(fig)

# 4 현재 회차 Inc 대 누적 Inc, 회차별 Brk
f3 = json.load(open(os.path.join(HERE, "fig3_results.json")))
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
cols = ["#1f5fae", "#e08a3c", "#3a9a5c", "#c0392b", "#7d5ba6"]
for c, a in zip(cols, AG):
    inc = f3[a]["inc"]; cur = [inc[t][0] for t in ("2", "3", "4")]; hist = [inc[t][1] for t in ("2", "3", "4")]
    axs[0].plot([2, 3, 4], hist, color=c, marker="o", ms=3, label=a); axs[0].plot([2, 3, 4], cur, color=c, ls=":", lw=0.8)
    axs[1].plot([2, 3, 4], [f3[a]["brk"][t][0] for t in ("2", "3", "4")], color=c, marker="o", ms=3, label=a)
axs[0].set_title("누적 Inc(실선)는 떨어지고 현재 회차 Inc(점선)는 90% 안팎", fontsize=8); axs[0].set_xlabel("회차"); axs[0].set_ylabel("Inc (%)"); axs[0].set_xticks([2, 3, 4])
axs[1].set_title("회차별 Break (Core Set)", fontsize=8); axs[1].set_xlabel("회차"); axs[1].set_ylabel("Break (%)"); axs[1].set_xticks([2, 3, 4]); axs[1].legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_inc_brk_turns.png"), dpi=150); plt.close(fig)
print("ok")
