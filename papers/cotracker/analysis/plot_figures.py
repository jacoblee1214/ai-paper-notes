"""우리가 그리는 그래프 3개. arch_cost_results.json, verify_tables_results.json을 읽는다.
실행(analysis/에서): python3 -I plot_figures.py   (모델 호출 없음, matplotlib만 사용)"""
import json, os, importlib.util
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
V = json.load(open("verify_tables_results.json"))
os.makedirs("../publish/blog/images", exist_ok=True)
os.makedirs("../report/figures", exist_ok=True)
def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# arch_cost.py 의 메모리·MAC 함수를 그대로 가져와 곡선을 그린다(파일 이름이 숫자로 시작하지 않으므로 import 가능)
spec = importlib.util.spec_from_file_location("arch_cost", "arch_cost.py")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)

# 1) N 에 따른 메모리와 계산량
Ns = [int(10 ** (2 + 0.1 * i)) for i in range(0, 31)]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
GB = 1e9
ax[0].plot(Ns, [ac.mem_bytes(n, False)[0] / GB for n in Ns], color="#c0392b", label="전체 자기어텐션 (sim·softmax 명시 생성)")
ax[0].plot(Ns, [ac.mem_bytes(n, False, True)[0] / GB for n in Ns], color="#e59866", ls="--", label="전체 자기어텐션 (fused, 어텐션 메모리 0)")
ax[0].plot(Ns, [ac.mem_bytes(n, True)[0] / GB for n in Ns], color="#2b5aa8", label="프록시 K=64")
ax[0].axhline(80, color="k", lw=.8, ls=":"); ax[0].text(110, 85, "80 GB", fontsize=8)
for n, c in ((9409, "#c0392b"), (69169, "#2b5aa8")):
    ax[0].axvline(n, color=c, lw=.6, alpha=.6)
ax[0].text(9409 * 1.05, 2, "97²\n(표 6)", fontsize=7, color="#c0392b"); ax[0].text(69169 * 1.05, 2, "263²\n(표 6)", fontsize=7, color="#2b5aa8")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(1, 1000)
ax[0].set_xlabel("트랙 수 N"); ax[0].set_ylabel("메모리 근사 (GB, 창 1개)"); ax[0].legend(fontsize=6.5, loc="upper left")
ax[0].set_title("메모리: 한도를 정하는 항이 바뀐다", fontsize=9); ax[0].grid(alpha=.3)
ax[1].plot(Ns, [ac.macs_per_iter(n, False)["total"] / 1e9 for n in Ns], color="#c0392b", label="전체 자기어텐션")
ax[1].plot(Ns, [ac.macs_per_iter(n, True)["total"] / 1e9 for n in Ns], color="#2b5aa8", label="프록시 K=64")
ax[1].plot(Ns, [ac.macs_per_iter(n, True)["corr"] / 1e9 for n in Ns], color="#7f8c8d", ls="--", label="상관 볼륨(N x HW)")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("트랙 수 N"); ax[1].set_ylabel("GMAC (창 1개, 반복 1회)")
ax[1].set_title("계산량: 전체 자기어텐션은 N 이 크면 N² 지배", fontsize=9); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
save(fig, "own_attention_scaling")

# 2) 판별 "단일 점·지원 점 없음" 기준선과 최종 값 (DAVIS first AJ)
fig, ax = plt.subplots(figsize=(6.4, 3.5))
labels = ["v1 (2023-07)", "v2 (2023-12)", "v3 (2024-10)"]
joint_no_support = [39.8, 41.1, 55.6]
time_only = [56.3, 58.3, None]
final = [60.6, 62.2, 62.2]
x = range(3); w = 0.26
ax.bar([i - w for i in x], joint_no_support, w, color="#c0392b", label="지원 점 없는 단일 점")
ax.bar([i for i in x], [t if t is not None else 0 for t in time_only], w, color="#9db7e0", label="시간 어텐션만(재학습)")
ax.bar([i + w for i in x], final, w, color="#2b5aa8", label="최종 설정(전역+국소 지원 점)")
for i in x:
    ax.text(i - w, joint_no_support[i] + .8, f"{joint_no_support[i]}", ha="center", fontsize=7)
    if time_only[i] is not None: ax.text(i, time_only[i] + .8, f"{time_only[i]}", ha="center", fontsize=7)
    else: ax.text(i, 3, "해당 없음", ha="center", fontsize=7, color="#7f8c8d")
    ax.text(i + w, final[i] + .8, f"{final[i]}", ha="center", fontsize=7)
ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylim(0, 80); ax.set_ylabel("TAP-Vid-DAVIS first AJ")
ax.set_title("같은 설정의 기준선 값이 판마다 달라진다 (논문 표 1, 3, 4, 7)", fontsize=9); ax.legend(fontsize=6.5, loc="upper center", ncol=3); ax.grid(axis="y", alpha=.3)
save(fig, "own_ablation_by_version")

# 3) 효과 크기 z 의 민감도 (DAVIS 30 영상)
Z = V["z_AJ_davis_30_videos"]
pick = ["표 7: 지원 점 전부 대 없음 (AJ +6.6)", "표 1: DAVIS first CoTracker 대 TAPIR (AJ +6.0)", "표 7: 국소 대 국소+전역 (AJ +1.8)",
        "표 6: 프록시 64 대 32 (AJ +2.0)", "표 7: 전역만 대 없음 (AJ +1.2)", "표 6: 프록시 64 대 0 (AJ +0.6)"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
sds = ["4", "8", "12", "16", "20"]
cols = ["#2b5aa8", "#5d86c9", "#e59866", "#d68910", "#c0392b", "#7b241c"]
for k, c in zip(pick, cols):
    ax.plot([int(s) for s in sds], [Z[k][s] for s in sds], "o-", color=c, ms=3, label=k.split(" (")[0] + " (" + k.split("(")[1])
ax.axhline(2, color="k", ls=":", lw=.8); ax.text(4.2, 2.15, "z = 2", fontsize=7)
ax.set_xlabel("영상 단위 짝지음 차이의 표준편차 σ_d 가정 (AJ 점)"); ax.set_ylabel("z = Δ / (σ_d / √30)")
ax.set_yscale("log"); ax.set_ylim(0.1, 15); ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"]); ax.minorticks_off(); ax.set_title("DAVIS 30개 영상으로 본 절제 차이의 크기", fontsize=9)
ax.legend(fontsize=6, loc="upper right"); ax.grid(alpha=.3, which="both")
save(fig, "own_effect_z")
print("ok")
