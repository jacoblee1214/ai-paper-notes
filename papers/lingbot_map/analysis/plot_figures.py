"""LingBot-Map 분석 그래프 네 장(report/figures/own_*.png). recompute_results.json과 인쇄된 표 값만 읽는다.
실행: python3 -I analysis/plot_figures.py  (먼저 recompute.py)"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b23a48", "#3a8f5c"
R = json.loads((HERE / "recompute_results.json").read_text())

# 1. v2 -> v3 같은 모델 이름의 인쇄 수치 변화
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
keys = ["ETH3D F1", "ETH3D ATE", "ETH3D AUC3", "Oxford sparse ATE", "Oxford dense ATE", "T&T AUC3", "T&T ATE", "7-Scenes F1", "NRGBD F1"]
vals = [R["v2_to_v3"][k]["rel_pct"] for k in keys]
cols = [RED if abs(v) >= 10 else GREY for v in vals]
ax[0].barh(range(len(keys)), vals, color=cols)
for i, v in enumerate(vals):
    a, b = R["v2_to_v3"][keys[i]]["v2"], R["v2_to_v3"][keys[i]]["v3"]
    ax[0].text(v + (2 if v >= 0 else -2), i, f"{a} → {b}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
ax[0].set_yticks(range(len(keys))); ax[0].set_yticklabels(keys); ax[0].invert_yaxis()
ax[0].axvline(0, color="k", lw=0.8); ax[0].set_xlim(-45, 125)
ax[0].set_xlabel("LingBot-Map 행의 상대 변화 (%), v2 → v3")
ax[0].set_title("같은 모델 이름의 인쇄 수치가 판마다 달라짐\n(F1·AUC는 클수록, ATE는 작을수록 좋음)", fontsize=10)
d = R["v2_to_v3_table4_baseline_auc30_mean_delta"]
ax[1].bar([0, 1, 2], [d["ETH3D"], d["7-Scenes"], d["T&T"]], color=ORANGE, width=0.55)
for i, v in enumerate([d["ETH3D"], d["7-Scenes"], d["T&T"]]):
    ax[1].text(i, v + (0.4 if v >= 0 else -1.0), f"{v:+.1f}", ha="center", fontsize=10)
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_xticks([0, 1, 2]); ax[1].set_xticklabels(["ETH3D", "7-Scenes", "T&T"])
ax[1].set_ylabel("기준선 8개의 AUC@30 평균 변화"); ax[1].set_ylim(-10, 4)
ax[1].set_title("표 4 기준선도 AUC만 바뀜(ATE 변화 ≤ 0.01)\n→ AUC 계산 방식이 v3에서 달라졌다는 신호", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "own_version_shift.png", dpi=150); plt.close()

# 2. 문맥 토큰과 KV 캐시 크기
def ctx(T, M, n, k, m=1):
    t = math.ceil(T / m); full = min(t, n + k)
    return full * (M + 6) + max(t - full, 0) * 6
Ts = [64, 128, 320, 640, 1000, 2000, 3840, 6000, 10000]
per_tok = R["kv_bytes_per_token"]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
series = [("인과(전체 기록), M=999", [t * 1005 for t in Ts], RED, "-"),
          ("GCA n=8 k=64 간격 1, M=999", [ctx(t, 999, 8, 64) for t in Ts], BLUE, "-"),
          ("GCA 자동 간격(≤320프레임 캐시), M=999", [ctx(t, 999, 8, 64, m=max(1, math.ceil(t / 320))) for t in Ts], GREEN, "-"),
          ("GCA n=3 k=16, 논문 가정 M=500", [ctx(t, 500, 3, 16) for t in Ts], GREY, "--")]
for lab, ys, c, ls in series:
    ax[0].plot(Ts, ys, ls, color=c, label=lab, marker="o", ms=3)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("스트림 프레임 수 T"); ax[0].set_ylabel("프레임당 어텐션이 보는 토큰 수")
ax[0].legend(fontsize=7.5); ax[0].set_title("문맥 토큰: 6토큰/프레임 꼬리는 남고 이미지 토큰은 상수", fontsize=10)
for lab, ys, c, ls in series[:3]:
    ax[1].plot(Ts, [y * per_tok / 1e9 for y in ys], ls, color=c, label=lab, marker="o", ms=3)
ax[1].axhline(80, color="k", lw=0.8, ls=":"); ax[1].text(70, 90, "80 GB(H800급)", fontsize=8)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("스트림 프레임 수 T"); ax[1].set_ylabel("KV 캐시 크기 (GB, bf16, 24층, 가중치 제외)")
ax[1].set_title("518×378에서 패치 999개/프레임으로 계산한 KV 캐시", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "own_context_growth.png", dpi=150); plt.close()

# 3. 희소 → 조밀 ATE와 캐시 프레임 수
names = ["CUT3R", "TTT3R", "Wint3R", "InfiniteVGGT", "Stream3R-w", "LingBot-Map"]
sp = [18.16, 19.35, 21.10, 30.49, 33.03, 5.37]; de = [32.47, 25.05, 32.90, 31.75, 33.73, 5.60]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
x = range(len(names))
ax[0].bar([i - 0.2 for i in x], sp, 0.4, color=BLUE, label="희소 320프레임"); ax[0].bar([i + 0.2 for i in x], de, 0.4, color=ORANGE, label="조밀 3,840프레임")
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(names, rotation=20, fontsize=8.5); ax[0].set_ylabel("Oxford Spires ATE (m, 10 장면)"); ax[0].legend(fontsize=8)
ax[0].set_title("표 3: LingBot-Map의 희소→조밀 증가는 +0.23 m\n(기준선 중 InfiniteVGGT·Stream3R-w는 이미 30 m 안팎)", fontsize=10)
N = [320, 1000, 3840, 10000]
frames_m1 = N
frames_auto = [math.ceil(n / R["auto_keyframe_interval"][str(n)]) for n in N]
ax[1].plot(N, frames_m1, "-o", color=RED, label="간격 1(논문 4.4절 기본)"); ax[1].plot(N, frames_auto, "-o", color=GREEN, label="자동 간격(공개 벤치마크 설정)")
ax[1].axhline(320, color="k", lw=0.8, ls=":"); ax[1].text(330, 360, "학습 RoPE 범위 320", fontsize=8)
ax[1].axhline(R["special_pool"]["capacity_frames"], color=GREY, lw=0.8, ls="--"); ax[1].text(330, 4100, "특수 토큰 풀 용량 약 3,829프레임(코드 산술)", fontsize=8)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("입력 프레임 수"); ax[1].set_ylabel("KV 캐시에 들어가는 프레임 수")
ax[1].legend(fontsize=8); ax[1].set_title("조밀 3,840프레임에서 자동 간격 12면 캐시는 320프레임", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "own_oxford_drift.png", dpi=150); plt.close()

# 4. 절제 증가분과 평가 프로토콜 변화의 크기
a = R["ablation_relative_ate_change_pct"]; p = R["protocol_shift_relative_ate_change_pct"]
lab = ["앵커 초기화\n(행1→2)", "문맥 토큰\n(행2→4)", "상대 손실\n(행3→4)", "Video RoPE\n(행4→5)", "창 64 대 전체\n(표 8)"]
v = [a["anchor init (row1->2) ATE"], a["context tokens (row2->4) ATE"], a["rel loss (row3->4) ATE"], a["video RoPE (row4->5) ATE"], a["window64 vs full ATE"]]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.bar(range(5), v, color=BLUE, width=0.55, label="절제 표 7·8 (TartanGround, 1회)")
ax.bar([5.3, 6.3], [p["Oxford sparse (v2->v3)"], p["Oxford dense (v2->v3)"]], color=RED, width=0.55, label="v2→v3 같은 모델 이름 (Oxford)")
for i, y in enumerate(v + [p["Oxford sparse (v2->v3)"], p["Oxford dense (v2->v3)"]]):
    xx = i if i < 5 else (5.3 if i == 5 else 6.3)
    ax.text(xx, y - 1.8, f"{y:.1f}%", ha="center", fontsize=9)
ax.set_xticks(list(range(5)) + [5.3, 6.3]); ax.set_xticklabels(lab + ["Oxford 희소\nv2→v3", "Oxford 조밀\nv2→v3"], fontsize=8)
ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("ATE 상대 변화 (%)"); ax.set_ylim(-27, 3); ax.legend(fontsize=8, loc="lower left")
ax.set_title("절제의 ATE 이득(-5 ~ -20%)은 평가 프로토콜 변화(-16 ~ -21%)와 같은 크기", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "own_ablation_vs_shift.png", dpi=150); plt.close()
print("wrote 4 figures")
