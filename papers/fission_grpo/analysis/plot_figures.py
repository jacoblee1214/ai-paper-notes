"""우리가 그리는 그래프 4장. recompute_results.json, data_overlap_results.json 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
O = json.load(open("recompute_results.json"))
D = json.load(open("data_overlap_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"
def save(fig, n): fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# 1) BFCL 전체 정확도: GRPO, 최강 기준선, Fission (n=800, Wilson 95%)
cmp_ = {c["label"]: c for c in O["bfcl_comparisons"]}
fig, ax = plt.subplots(figsize=(7.6, 4.2))
sizes = ["1.7B", "4B", "8B"]
for i, sz in enumerate(sizes):
    g = cmp_[f"{sz} BFCL overall Fission vs GRPO"]
    bk = [k for k in cmp_ if k.startswith(f"{sz} BFCL overall Fission vs best baseline")][0]
    b = cmp_[bk]; name = bk.split("(")[1].rstrip(")")
    items = [("GRPO", g["a_pct"], g["k_a"], GREY), (name, b["a_pct"], b["k_a"], ORANGE), ("Fission", g["b_pct"], g["k_b"], BLUE)]
    if name == "GRPO": items = [items[0], items[2]]
    for j, (lab, v, k, col) in enumerate(items):
        x = i * 4 + j
        lo, hi = wilson(k, 800)
        ax.bar(x, v, 0.8, color=col); ax.plot([x, x], [lo, hi], color="black", lw=1)
        ax.text(x, hi + 0.8, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.text(i * 4 + 1, -5.5, f"Fission-GRPO 차이 = {g['diff_pts']:+.2f}p ({g['mcnemar_range']['d_tasks']}과제)", ha="center", fontsize=8)
ax.set_xticks([i * 4 + 1 for i in range(3)]); ax.set_xticklabels([f"Qwen3-{s}" for s in sizes]); ax.tick_params(axis="x", pad=18)
ax.set_ylabel("BFCL v4 Multi-Turn 전체 정확도 (%, 800과제)"); ax.set_ylim(0, 58)
ax.legend(handles=[Patch(color=GREY, label="GRPO"), Patch(color=ORANGE, label="최강 기준선(크기별)"), Patch(color=BLUE, label="Fission-GRPO")], fontsize=8, loc="upper left")
ax.set_title("표 1의 BFCL 전체: 단일 실행, 막대 선은 Wilson 95% (우리 계산)", fontsize=10)
save(fig, "own_bfcl_overall")

# 2) 그림 3 분해: 정확도 증분 = 오류 없는 성공 + 회복률 효과 + 오류 빈도 효과
cats = ["miss_param", "miss_func", "base", "long"]; labs = {"miss_param": "Miss Param", "miss_func": "Miss Func", "base": "Base", "long": "Long Context"}
dec = {r["cat"]: r for r in O["fig3_decomposition"]}
fig, ax = plt.subplots(figsize=(7.6, 4.0))
for i, c in enumerate(cats):
    r = dec[c]; parts = [("오류 없이 성공(one-shot)", r["delta_one_shot"] * 100, GREY), ("회복률 효과", r["effect_recovery_rate"] * 100, BLUE), ("오류 빈도 효과", r["effect_error_frequency"] * 100, ORANGE)]
    pos = neg = 0
    for lab, v, col in parts:
        if v >= 0: ax.bar(i, v, 0.55, bottom=pos, color=col); pos += v
        else: ax.bar(i, v, 0.55, bottom=neg, color=col); neg += v
    ax.plot(i, r["delta_acc"] * 100, "k_", ms=22, mew=2)
    ax.text(i, max(pos, r["delta_acc"] * 100) + 0.4, f"Δ정확도 {r['delta_acc']*100:+.1f}", ha="center", fontsize=8)
ax.axhline(0, color="black", lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels([labs[c] for c in cats]); ax.set_ylabel("Fission 빼기 GRPO (%p, Qwen3-8B)")
ax.legend(handles=[Patch(color=GREY, label="오류 없이 성공"), Patch(color=BLUE, label="회복률 효과"), Patch(color=ORANGE, label="오류 빈도 효과"), Line2D([], [], color="k", marker="_", ls="", ms=12, mew=2, label="합(정확도 변화)")], fontsize=8, ncol=2, loc="upper left")
ax.set_ylim(-7, 11); ax.set_title("그림 3의 분해: acc = one-shot + P(오류)·회복률 (인쇄값에서 역산)", fontsize=10)
save(fig, "own_fig3_decomposition")

# 3) 학습 도구 라이브러리 11개와 BFCL 겹침
libs = D["libraries"]
fig, ax = plt.subplots(figsize=(7.6, 4.0))
order = sorted(libs, key=lambda x: (x["bfcl_backend"] is None, -x["rows"]))
names = {"gorilla_file_system": "파일 시스템", "math_api": "수학", "message_api": "메시지", "posting_api": "게시(Twitter)", "ticket_api": "티켓", "trading_bot": "주식 거래", "travel_booking": "여행 예약", "vehicle_control": "차량 제어"}
for i, x in enumerate(order):
    col = BLUE if x["bfcl_backend"] else GREY
    ax.barh(i, x["rows"], color=col)
    extra = {"add_allergy": "의료", "add_saved_address": "배송", "activate_home_scene": "스마트홈"}.get(x["first_tools"][0] if x["first_tools"] else "", "기타") if not x["bfcl_backend"] else None
    lab = (names[x["bfcl_backend"]] if x["bfcl_backend"] else extra + "(BFCL에 없음)") + f" (도구 {x['bfcl_named_tools']}/{x['n_tools']}이 BFCL 이름)"
    ax.text(x["rows"] + 1.5, i, lab, va="center", fontsize=8)
ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, 215); ax.set_xlabel("학습 행 수 (공개 630개)")
ax.legend(handles=[Patch(color=BLUE, label=f"BFCL 백엔드의 도구 이름을 쓰는 라이브러리 (8개, {D['rows_in_bfcl_backed_libraries']}행)"), Patch(color=GREY, label="그 밖의 라이브러리 (3개)")], fontsize=8, loc="lower right")
ax.set_title("학습 도구 라이브러리 11개 중 8개가 BFCL multi-turn 백엔드와 도구 이름을 공유", fontsize=10)
save(fig, "own_train_overlap")

# 4) TAU: Fission − GRPO 차이와 근사 95% 구간(과제 수 n 대 3시행 가정 n)
tau = O["tau_vs_grpo"]; cols = ["t1_retail", "t1_airline", "t2_retail", "t2_airline", "t2_telecom"]
cl = {"t1_retail": "TAU1 Retail", "t1_airline": "TAU1 Airline", "t2_retail": "TAU2 Retail", "t2_airline": "TAU2 Airline", "t2_telecom": "TAU2 Telecom"}
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
for ax, sz in zip(axs, ("4B", "8B")):
    for i, c in enumerate(cols):
        rows = sorted([t for t in tau if t["size"] == sz and t["col"] == c], key=lambda t: t["n"])
        for dx, t, col in ((-0.12, rows[0], RED), (0.12, rows[1], BLUE)):
            p1, p2, n = t["grpo"] / 100, t["fission"] / 100, t["n"]
            d = 100 * (p2 - p1); se = 100 * math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
            ax.errorbar(i + dx, d, yerr=1.96 * se, fmt="o", color=col, ms=4, capsize=2)
    ax.axhline(0, color="black", lw=0.6); ax.set_xticks(range(5)); ax.set_xticklabels([cl[c] for c in cols], rotation=30, ha="right", fontsize=8); ax.set_title(f"Qwen3-{sz}", fontsize=10)
axs[0].set_ylabel("Fission 빼기 GRPO (%p)")
axs[1].legend(handles=[Line2D([], [], marker="o", color=RED, ls="", label="과제 수 n (시행 상관을 무시하지 않음)"), Line2D([], [], marker="o", color=BLUE, ls="", label="3시행 가정 n (낙관적)")], fontsize=7.5, loc="upper right")
fig.suptitle("TAU 칸별 차이와 근사 95% 구간 (비짝 Wald, 시행 수는 인쇄 격자에서 추정)", fontsize=10)
save(fig, "own_tau_vs_grpo")
print("ok")
