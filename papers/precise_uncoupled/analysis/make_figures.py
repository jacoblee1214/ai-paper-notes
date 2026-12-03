"""우리가 그린 그래프 세 장. analysis/recompute_results.json을 읽는다. 실행: python3 -I analysis/make_figures.py"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for p in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
r = json.load(open(os.path.join(HERE, "recompute_results.json")))

# 그림 1: 업테이크 정의별
mx = {(c["dataset"], c["actor"], c["protocol"]): c for c in r["matrix_2x5"]["cells"]}
leg = r["table10_11_recomputed"]
labs = ["논문 CouplingRate\n(Omni-MATH, gpt-oss)", "엄격 사전 게이트 업테이크\n(Omni-MATH, gpt-oss)", "엄격 사전 게이트 업테이크\n(Omni-MATH, Gemma-4)"]
per = [100*leg["per"]["coupling_tp_weighted"]] + [100*mx[("omnimath2", a, "per")]["uptake"][0]/mx[("omnimath2", a, "per")]["uptake"][1] for a in ["gpt_oss_120b", "gemma_4_31b"]]
bc = [100*leg["broadcast"]["coupling_tp_weighted"]] + [100*mx[("omnimath2", a, "broadcast")]["uptake"][0]/mx[("omnimath2", a, "broadcast")]["uptake"][1] for a in ["gpt_oss_120b", "gemma_4_31b"]]
fig, ax = plt.subplots(figsize=(7, 3.6))
x = range(3)
ax.bar([i-0.18 for i in x], per, 0.36, label="PER", color="#c9c6bb")
ax.bar([i+0.18 for i in x], bc, 0.36, label="Broadcast", color="#1f5fae")
for i in x:
    ax.text(i-0.18, per[i]+1, f"{per[i]:.1f}", ha="center", fontsize=8); ax.text(i+0.18, bc[i]+1, f"{bc[i]:.1f}", ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(labs, fontsize=8); ax.set_ylabel("%"); ax.set_ylim(0, 105); ax.legend(fontsize=8)
ax.set_title("정의에 따라 PER 대 Broadcast 업테이크 순서가 뒤집힙니다", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_uptake_definitions.png"), dpi=170); plt.close()

# 그림 2: 티어별 Broadcast-PER (쌍 McNemar, 정규근사 구간)
ts, d, lo, hi, sig = [], [], [], [], []
for t in r["by_tier"]:
    n = t["n"]; b = t["B-P"]["a_only"]; c = t["B-P"]["b_only"]
    m = (b-c)/n; se = math.sqrt(max(b+c-(b-c)**2/n, 0))/n
    ts.append(t["tier"]); d.append(100*m); lo.append(100*(m-1.96*se)); hi.append(100*(m+1.96*se)); sig.append(t["B-P"]["p_holm10"] < 0.05)
fig, ax = plt.subplots(figsize=(7, 3.6))
cols = ["#1f5fae" if s else "#9bb7d9" for s in sig]
ax.bar(ts, d, color=cols)
ax.errorbar(ts, d, yerr=[[a-b for a, b in zip(d, lo)], [b-a for a, b in zip(d, hi)]], fmt="none", color="k", lw=1)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(ts); ax.set_xlabel("난이도 티어 (3, 10은 n=20, 15)"); ax.set_ylabel("Broadcast - PER 최종 정확도 (%p)")
ax.set_title("티어별 격차: 진한 막대는 Holm 보정 후 p<0.05 (티어 4, 5만)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_tier_gap.png"), dpi=170); plt.close()

# 그림 3: 개입(논문 표 14)
names = ["PER", "PER+ACK", "PER+EMB", "Broadcast"]
fin = [85.2, 82.5, 86.3, 89.2]; coup = [33.6, 20.0, 24.7, 93.5]; neg = [48.8, 79.2, 69.8, 26.2]
fig, ax = plt.subplots(figsize=(7, 3.6)); w = 0.26
xs = range(4)
ax.bar([i-w for i in xs], fin, w, label="최종 정확도", color="#1f5fae")
ax.bar(list(xs), coup, w, label="CouplingRate (표 14)", color="#9bb7d9")
ax.bar([i+w for i in xs], neg, w, label="NeglectRate", color="#c9c6bb")
ax.set_xticks(list(xs)); ax.set_xticklabels(names); ax.set_ylabel("%"); ax.legend(fontsize=8)
ax.set_title("EMB는 정확도는 +1.1%p이지만 업테이크 지표는 기본 PER보다 나쁩니다", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_interventions.png"), dpi=170); plt.close()
print("ok")
