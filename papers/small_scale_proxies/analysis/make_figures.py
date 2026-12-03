"""우리가 그린 그래프 네 장. analysis/*_results.json과 *_points.json을 읽는다. 실행: python3 -I analysis/make_figures.py"""
import json, os, math
import numpy as np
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
J = lambda n: json.load(open(os.path.join(HERE, n)))
ic, lr, f9, f10, f1 = J("instability_checks_results.json"), J("lr_sensitivity_recompute_results.json"), J("fig9_points.json"), J("fig10_points.json"), J("fig1_points.json")
BLUE, ORANGE, RED = "#1f5fae", "#e67e22", "#c0392b"

# 1) 그림 1 아래 패널 재계산
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for key, col, name in (("qk_true", BLUE, "qk-layernorm 있음"), ("qk_false", ORANGE, "없음")):
    mk = f1["bottom_markers"][key]
    ax[0].loglog([10 ** a for a, b in mk], [10 ** b for a, b in mk], "o", color=col, label=name + " (그림의 값)")
rows = lr["qk_true"]
ax[0].loglog([r["N"] for r in rows], [r["S_from_points_no_div"] for r in rows], "x", color="k", ms=7, label="위 패널 점에서 다시 계산 (발산 없는 곡선)")
ax[0].set_xlabel("파라미터 수 N"); ax[0].set_ylabel("LR sensitivity"); ax[0].legend(fontsize=7)
ax[0].set_title("재계산이 그림 값과 0.2~2.3% 이내로 일치", fontsize=9)
for cv, c in zip(f1["top"]["qk_true"], plt.cm.Blues(np.linspace(0.35, 0.95, 8))):
    ax[1].semilogx([10 ** a for a, b in cv[:8]], [b for a, b in cv[:8]], "-o", ms=2.5, color=c)
for cv, c in zip(f1["top"]["qk_false"], plt.cm.Oranges(np.linspace(0.35, 0.95, 8))):
    pts = [(a, b) for a, b in cv if b < 4.35]
    ax[1].semilogx([10 ** a for a, b in pts], [b for a, b in pts], "--o", ms=2.5, color=c)
ax[1].set_ylim(2.4, 4.4); ax[1].set_xlabel("학습률"); ax[1].set_ylabel("최종 평가 손실")
ax[1].set_title("읽어 낸 LR-손실 곡선 (실선 qk-ln, 점선 없음; 위로 잘린 발산 점은 생략)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_lr_sensitivity.png"), dpi=170); plt.close()

# 2) 가중치 크기 s에 따른 최대 logit, 엔트로피
rows = ic["A_B_scale_sweep"]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for q, col, name in ((False, ORANGE, "qk-layernorm 없음"), (True, BLUE, "qk-layernorm 있음")):
    rr = [r for r in rows if r["qk_ln"] == q]
    ax[0].loglog([r["s"] for r in rr], [r["max_logit"] for r in rr], "o-", color=col, label=name)
    ax[1].semilogx([r["s"] for r in rr], [r["ent_norm"] for r in rr], "o-", color=col, label=name)
s = np.array([1, 256]); ax[0].loglog(s, 5.0 * s ** 2.0, ":", color="gray", label="s^2 기울기")
ax[0].axhline(1e4, color=RED, lw=0.6, ls="--"); ax[0].text(1.1, 1.3e4, "논문의 발산 문턱 1e4", fontsize=7, color=RED)
ax[0].set_xlabel("q,k 가중치 배율 s (초기화 대비)"); ax[0].set_ylabel("최대 attention logit"); ax[0].legend(fontsize=7)
ax[0].set_title("무작위 초기화, 순전파만: logit ~ s^2", fontsize=9)
ax[1].set_xlabel("q,k 가중치 배율 s"); ax[1].set_ylabel("정규화 softmax 엔트로피 (1=균일)"); ax[1].legend(fontsize=7)
ax[1].set_title("s=4에서 이미 0.06으로 붕괴 (qk-ln은 0.90 유지)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_attention_logit.png"), dpi=170); plt.close()

# 3) 그림 9 재적합
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
for a, row in zip(ax, [r for r in f9 if r["lr"] in (0.003, 0.01, 0.03)]):
    pts = row["false_log10N_log10logit"]
    X = np.array([p[0] for p in pts]); Y = np.array([p[1] for p in pts])
    a.plot(10 ** X[X < 9.5], 10 ** Y[X < 9.5], "o", color=ORANGE, label="qk-ln 없음 (읽은 점)")
    xx = np.linspace(6.9, 9.75, 100)
    c2 = np.polyfit(X[X < 9.5], Y[X < 9.5], 2); c1 = np.polyfit(X[X < 9.5], Y[X < 9.5], 1)
    a.plot(10 ** xx, 10 ** np.polyval(c2, xx), "-", color="k", lw=1, label="2차 적합")
    a.plot(10 ** xx, 10 ** np.polyval(c1, xx), "--", color="gray", lw=1, label="1차 적합")
    if row["red"]: a.plot([4.8e9], [10 ** row["red"][1]], "*", color=RED, ms=11, label="4.8B 실측")
    a.axhline(1e4, color=RED, lw=0.5, ls=":"); a.set_xscale("log"); a.set_yscale("log"); a.set_title(f"LR={row['lr']}", fontsize=9); a.set_xlabel("파라미터 수")
ax[0].set_ylabel("최대 attention logit (블록 0, 2000스텝)"); ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_fig9_refit.png"), dpi=170); plt.close()

# 4) weight decay 분리/결합과 AdamW eps
G = ic["G_wd"]; F = ic["F_adam_eps"]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
e = [g["eta"] for g in G]
ax[0].loglog(e, [g["tau_steps_independent"] for g in G], "o-", color=BLUE, label="분리(lambda=1e-4): 시간 상수")
ax[0].loglog(e, [g["tau_steps_coupled"] for g in G], "s-", color=ORANGE, label="결합(lambda=0.1): 시간 상수")
ax[0].axhline(1e5, color="gray", lw=0.6, ls=":"); ax[0].text(3.2e-4, 1.15e5, "총 스텝 1e5", fontsize=7, color="gray")
ax[0].set_xlabel("최대 학습률 eta"); ax[0].set_ylabel("감쇠 시간 상수 (스텝)"); ax[0].legend(fontsize=7)
ax[0].set_title("두 방식은 eta=1e-3에서만 같고 그 위로 갈수록 갈라집니다", fontsize=8)
g = [r["grad_rms"] for r in F]
ax[1].loglog(g, [r["update_rms_noise_step10"] for r in F], "o-", color=BLUE, label="잡음 기울기 (10스텝)")
ax[1].loglog(g, [r["update_const_grad_step10"] for r in F], "s--", color=ORANGE, label="일정한 기울기: g/(g+eps)")
ax[1].axvline(1e-8, color=RED, lw=0.6, ls=":"); ax[1].text(1.2e-8, 1.5e-4, "eps=1e-8", fontsize=7, color=RED)
ax[1].set_xlabel("기울기 RMS"); ax[1].set_ylabel("편향 보정 Adam 갱신 RMS"); ax[1].legend(fontsize=7)
ax[1].set_title("기울기 RMS가 eps 아래로 내려가면 갱신이 비례해 줄어듭니다", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_wd_eps.png"), dpi=170); plt.close()
print("ok")
