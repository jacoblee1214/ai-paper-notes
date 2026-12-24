"""tables_recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png, 논문 그림은 쓰지 않음).
실행: python3 -I analysis/plot_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "tables_recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"

# 1. 표 1: 값 / 중앙값 (로그), 기준 1,000배와 굵은 글씨 여부, 중앙값 반올림 범위
fig, ax = plt.subplots(figsize=(7.4, 4.2))
x = 0
ticks, labels = [], []
for m, rows in d["table1_massive_criterion"].items():
    for r in rows:
        lo, hi = r["ratio_range"]
        col = BLUE if r["bold_in_paper"] else GREY
        ax.bar(x, r["ratio_to_median"], color=col, width=0.75)
        ax.plot([x, x], [lo, hi], color="#222", lw=1.2)
        ticks.append(x)
        labels.append(r["cell"].replace("top", "상위 "))
        x += 1
    x += 0.8
ax.set_yscale("log")
ax.axhline(1000, color=RED, lw=1, ls="--")
ax.text(6.3, 1180, "기준: 약 1,000배", color=RED, fontsize=7.5, ha="center", bbox=dict(fc="white", ec="none", pad=1))
ax.set_xticks(ticks)
ax.set_xticklabels(labels, rotation=70, fontsize=7)
ax.set_ylabel("활성 크기 / 중앙값 (표 1)")
ax.set_title("표 1: 굵은 글씨(파랑)는 > 100 이고 중앙값의 약 1,000배 이상인 칸\n세로선은 중앙값 반올림(+-0.05)이 만드는 비의 범위. LLaMA2-7B 상위 5와 Mixtral 상위 5는 경계", fontsize=8.5)
ax.text(2.5, 2e5, "LLaMA2-7B", fontsize=8, ha="center")
ax.text(9.3, 2e5, "LLaMA2-13B", fontsize=8, ha="center")
ax.text(16.1, 2e5, "Mixtral-8x7B", fontsize=8, ha="center")
ax.set_ylim(5, 4e5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_ratio_median.png"), dpi=170)
plt.close(fig)

# 2. 표 3: 제로샷 평균 정확도 (원래, 평균 대체, 0 대체)와 확률 수준 40%, 비짝지음 95% 구간
fig, ax = plt.subplots(figsize=(6.6, 4.2))
w = 0.24
for i, (m, r) in enumerate(d["table3_zero_shot"].items()):
    se = r["se_unpaired_mean5_pp"]
    for j, (k, c, nm) in enumerate((("orig", BLUE, "원래"), ("mean", GREEN, "평균으로 대체"), ("zero", RED, "0으로 대체"))):
        ax.bar(i + (j - 1) * w, r[k], width=w, color=c, label=nm if i == 0 else None)
        ax.errorbar(i + (j - 1) * w, r[k], yerr=1.96 * se, color="#222", capsize=2, lw=1)
        ax.text(i + (j - 1) * w, r[k] + 2.2, f"{r[k]:.2f}", ha="center", fontsize=7)
ax.axhline(r["chance_mean_pp"], color="#444", ls="--", lw=1)
ax.text(0.5, r["chance_mean_pp"] + 1.0, "5과제 무작위 추측 평균 40%", fontsize=7, ha="center", bbox=dict(fc="white", ec="none", pad=1))
ax.set_xticks([0, 1])
ax.set_xticklabels(list(d["table3_zero_shot"].keys()))
ax.set_ylabel("제로샷 평균 정확도 (%)")
ax.set_ylim(0, 85)
ax.set_title("표 3: 0으로 바꾸면 확률 수준 아래로, 평균으로 바꾸면 변화 0.01-0.02pp\n오차 막대는 비짝지음 95%(과제 크기 가정), 평균 대체의 변화는 이보다 훨씬 작음", fontsize=8.5)
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_zero_shot.png"), dpi=170)
plt.close(fig)

# 3. RMSNorm: 거대 활성 토큰의 정규화 뒤 벡터 (구분자 토큰과 시작 토큰)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
names = ["구분자 토큰\n(2546.8, -1502.0)", "시작 토큰\n(767.6, -458.55)"]
rows = [d["rmsnorm_concentration"]["delimiter_token"], d["rmsnorm_concentration"]["start_token"]]
for i, r in enumerate(rows):
    ax.bar(i - 0.17, r["normalized"][0], width=0.32, color=BLUE, label="특징 2533" if i == 0 else None)
    ax.bar(i + 0.17, r["normalized"][1], width=0.32, color=ORANGE, label="특징 1415" if i == 0 else None)
    ax.text(i - 0.17, r["normalized"][0] + 2, f"{r['normalized'][0]:.1f}", ha="center", fontsize=8)
    ax.text(i + 0.17, r["normalized"][1] - 6, f"{r['normalized'][1]:.1f}", ha="center", fontsize=8)
    ax.text(i, 71, f"나머지 좌표 {r['rest_normalized']:.3f}\n두 좌표의 에너지 몫 {r['energy_share_of_two'] * 100:.2f}%", ha="center", fontsize=7)
ax.axhline(64, color=GREY, ls=":", lw=1)
ax.text(-0.45, 65, "최대 sqrt(4096)=64", fontsize=7, ha="left", color=GREY)
ax.set_xticks([0, 1])
ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(-45, 90)
ax.axhline(0, color="#444", lw=0.8)
ax.set_ylabel("RMSNorm 뒤 값 (g=1)")
ax.set_title("식 5 검산: 크기가 3.3배 달라도 정규화 뒤 두 값은 거의 같다\n(LLaMA2-7B 공식 코드 상수, 나머지 4,094좌표는 0.3로 가정)", fontsize=8.5)
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_rmsnorm.png"), dpi=170)
plt.close(fig)

# 4. 표 5와 6: register 평균 고정의 정확도 변화와 짝지은 95% 반폭 (불일치 쌍 비율 가정 격자)
fig, ax = plt.subplots(figsize=(6.8, 3.9))
rows = d["vit_tables"]["table5_6_register_fix"]
keys = list(rows.keys())
ys = list(range(len(keys)))[::-1]
for y, k in zip(ys, keys):
    r = rows[k]
    ax.barh(y, 2 * r["paired_halfwidth_pp"]["discord_5%"], left=-r["paired_halfwidth_pp"]["discord_5%"], color="#e1e8f2", height=0.6)
    ax.barh(y, 2 * r["paired_halfwidth_pp"]["discord_1%"], left=-r["paired_halfwidth_pp"]["discord_1%"], color="#a9bedd", height=0.6)
    ax.plot(r["delta_pp"], y, "o", color=RED if abs(r["delta_pp"]) >= 0.2 else BLUE, ms=5)
ax.axvline(0, color="#444", lw=1)
ax.set_yticks(ys)
ax.set_yticklabels([k.replace("dinov2reg_", "DINOv2-reg ").replace("mae_", "MAE ") for k in keys], fontsize=8)
ax.set_xlabel("Fix-Reg-Mean - 원래 (정확도 pp, 표 5와 6)")
ax.set_title("점은 보고된 변화(소수 첫째 자리). 진한 띠 = 불일치 1%, 연한 띠 = 5%일 때\n짝지은 95% 반폭(ImageNet 검증 50,000장 가정)", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_register_fix.png"), dpi=170)
plt.close(fig)
print("wrote figures to", OUT)
