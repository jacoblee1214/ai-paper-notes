"""PPO 분석의 수치 확인. 학습 없음, 고정 텐서·닫힌 식·공개 표 재계산만.

실행: python3 run_checks.py  (analysis/ 폴더에서)
결과: ppo/analysis/results.json
입력: ppo/paper/paper.txt (Table 6 재계산용. 이 파일이 없으면 표 6 재계산만 건너뛴다)
"""
import json
import math
import os
import re
import sys

import numpy as np
import torch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from minimal_impl import (ActorCritic, adam_steps, adaptive_beta_cycle, exact_kl_old_new, make_batch,  # noqa: E402
                          sgd_steps)

torch.set_default_dtype(torch.float64)
OUT = {}

# ------------------------------------------------------------------ 1. Table 6 에서 Table 2(2) 재계산
PAPER_TXT = os.path.join(HERE, "..", "paper", "paper.txt")
ROW = re.compile(r"^\s*([A-Za-z]+)\s+(-?\d+\.\d)\s+(-?\d+\.\d)\s+(-?\d+\.\d)\s*$")
rows = {}
if os.path.exists(PAPER_TXT):
    started = False
    for line in open(PAPER_TXT, encoding="utf-8"):
        if "A2C" in line and "ACER" in line and "PPO" in line and "Alien" not in line and not started:
            started = True
            continue
        m = ROW.match(line)
        if started and m:
            rows[m.group(1)] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
OUT["table6_rows_parsed"] = len(rows)
if len(rows) == 49:
    names = list(rows)
    M = np.array([rows[n] for n in names])  # 열: A2C, ACER, PPO
    wins = {"A2C": 0, "ACER": 0, "PPO": 0}
    ties = []
    for n, row in zip(names, M):
        mx = row.max()
        who = [k for k, v in zip(["A2C", "ACER", "PPO"], row) if v == mx]
        if len(who) > 1:
            ties.append((n, who))
        else:
            wins[who[0]] += 1
    OUT["table2_metric2_recount"] = {"wins": wins, "ties": ties, "paper_table2": {"A2C": 1, "ACER": 28, "PPO": 19, "Tie": 1}}
    ppo, acer, a2c = M[:, 2], M[:, 1], M[:, 0]

    def pair(x, y, label):
        w, l, t = int((x > y).sum()), int((x < y).sum()), int((x == y).sum())
        p = stats.binomtest(w, w + l, 0.5).pvalue
        return {"pair": label, "wins": w, "losses": l, "ties": t, "sign_test_two_sided_p": p}

    OUT["pairwise_sign_tests_table6"] = [pair(ppo, acer, "PPO vs ACER"), pair(ppo, a2c, "PPO vs A2C"), pair(acer, a2c, "ACER vs A2C")]
    # 정규화: A2C = 1 로 맞춘 비율(점수가 양수인 게임만)의 기하평균
    pos = (M > 0).all(axis=1)
    OUT["geomean_ratio_vs_a2c_positive_games"] = {
        "n_games": int(pos.sum()),
        "PPO": float(np.exp(np.log(ppo[pos] / a2c[pos]).mean())),
        "ACER": float(np.exp(np.log(acer[pos] / a2c[pos]).mean())),
        "PPO_over_ACER": float(np.exp(np.log(ppo[pos] / acer[pos]).mean())),
    }
    # 점수 규모: 한두 게임이 합을 지배하는지
    OUT["score_sum_share_top1"] = {"PPO": float(ppo.max() / ppo[ppo > 0].sum()), "game": names[int(ppo.argmax())]}
    OUT["atari_games_ppo_zero_or_neg_a2c_zero"] = [n for n, r in zip(names, M) if r[0] == 0.0]

# ------------------------------------------------------------------ 2. Table 1 민감도 (표준편차가 보고되지 않음)
t1 = {"No clipping or penalty": -0.39, "Clip eps=0.1": 0.76, "Clip eps=0.2": 0.82, "Clip eps=0.3": 0.70,
      "Adaptive KL 0.003": 0.68, "Adaptive KL 0.01": 0.74, "Adaptive KL 0.03": 0.71,
      "Fixed KL beta=0.3": 0.62, "Fixed KL beta=1": 0.71, "Fixed KL beta=3": 0.72, "Fixed KL beta=10": 0.69}
best = t1["Clip eps=0.2"]
gaps = {k: round(best - v, 2) for k, v in t1.items() if k != "Clip eps=0.2"}
n_runs = 21
mdd = {}
for s in (0.10, 0.20, 0.30):  # 가정한 실행 간 표준편차(정규화 점수 단위). 논문은 보고하지 않음
    se_diff = s * math.sqrt(2.0 / n_runs)
    mdd[str(s)] = {"se_of_difference": se_diff, "z_for_gap_0.06(eps0.2 vs eps0.1)": 0.06 / se_diff,
                   "z_for_gap_0.08(vs adaptive KL 0.01)": 0.08 / se_diff, "gap_needed_for_z2": 2 * se_diff}
OUT["table1_sensitivity"] = {"gaps_from_clip_0.2": gaps, "n_runs": n_runs, "assumed_sd_scenarios": mdd,
                             "n_distinct_settings": len(t1), "note": "논문은 분산·시드별 값을 보고하지 않음. 가정 SD 시나리오일 뿐 검정이 아님"}

# ------------------------------------------------------------------ 3. 클립이 비율을 가두지 못함 (정확한 기댓값 토이, 최대 10스텝)
z0 = torch.log(torch.tensor([0.1, 0.1, 0.8]))
adv = torch.tensor([1.0, 0.0, -1.0])
toy = {}
for lr in (0.5, 2.0):
    p = sgd_steps(z0, adv, lr, 10)
    toy[str(lr)] = {"r_action0": [round(x, 4) for x in p[:, 0].tolist()], "r_action2": [round(x, 4) for x in p[:, 2].tolist()]}
OUT["ratio_unbounded_toy"] = {"pi_old": [0.1, 0.1, 0.8], "advantage": [1.0, 0.0, -1.0], "eps": 0.2, "paths": toy}

# ------------------------------------------------------------------ 4. 한 배치 Adam ≤10 스텝: 클립 밖 비율과 기울기 0 표본 비율
adam_out = {}
for lr in (3e-4, 1e-2, 3e-2):
    torch.manual_seed(0)
    model = ActorCritic(8, 3, 64)
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(128, 8, generator=g)
    with torch.no_grad():  # 행동은 θ_old 정책에서 한 번 뽑은 고정 텐서(롤아웃 아님: 환경 없음, 이점은 무작위)
        mean0, std0 = model.dist_params(obs)
    act = mean0 + std0 * torch.randn(128, 3, generator=g)
    adv_b = torch.randn(128, generator=g)
    vt = torch.randn(128, generator=g)
    b = make_batch(model, obs, act, adv_b, vt)
    log = adam_steps(model, b, lr=lr, steps=10)
    adam_out[str(lr)] = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items()} for e in log]
OUT["adam_10_steps_random_batch"] = {"note": "무작위 초기 정책, 행동은 그 정책에서 뽑은 고정 텐서 128개, 이점은 무작위 N(0,1)(상관 구조 없음). 한 배치로 Adam 10스텝",
                                     "runs": adam_out}

# ------------------------------------------------------------------ 5. 적응 β 규칙의 한계 순환(d ∝ β^-2 모형, 순수 산술)
phases = np.exp(np.linspace(math.log(0.25), math.log(16), 3000, endpoint=False))
settled = [adaptive_beta_cycle(float(r0))[1] for r0 in phases]
# 이론: log4(d) 의 소수부가 불감대 폭 log4(2.25)=0.585 안에 들어와야 정착
OUT["adaptive_beta_cycle"] = {"model": "d(beta) = rho0 / beta^2, d_targ=1, 규칙: 4절(1.5, 2)",
                              "dead_band_width_in_log4": math.log(2.25, 4), "fraction_settling_over_log_uniform_rho0_3_periods": float(np.mean(settled)),
                              "example_rho0_1.8_tail": [round(x, 4) for x in adaptive_beta_cycle(1.8)[0]],
                              "caveat": "실제 d 는 K 에폭 최적화의 결과라 β^-2 를 정확히 따르지 않음. 규칙 자체의 구조(불감대 2.25배 < β 한 번 조정의 d 변화 4배)만 보인다"}

# ------------------------------------------------------------------ 6. TRPO 2차 근사 관계의 오차(범주형, 정확한 KL)
gg = torch.Generator().manual_seed(5)
S, K = 3, 4
Z0 = torch.randn(S, K, generator=gg)
A = torch.randn(S, K, generator=gg)
p_old = torch.softmax(Z0, -1)
obj = lambda Z: (p_old * (torch.softmax(Z, -1) / p_old) * A).sum(-1).mean()
mkl = lambda Z: exact_kl_old_new(Z0, Z).mean()
z = Z0.clone().requires_grad_(True)
(gr,) = torch.autograd.grad(obj(z), z)
F = torch.autograd.functional.hessian(lambda v: mkl(v.reshape(S, K)), Z0.reshape(-1))
Fp = torch.linalg.pinv(F, rcond=1e-10)
q = float(gr.reshape(-1) @ Fp @ gr.reshape(-1))
rel = {}
for d_targ in (1e-1, 1e-2, 1e-4, 1e-6):
    beta = math.sqrt(q / (2 * d_targ))
    delta = (Fp @ gr.reshape(-1) / beta).reshape(S, K)
    rel[str(d_targ)] = {"beta": beta, "kl_actual": float(mkl(Z0 + delta)), "rel_err": float(abs(mkl(Z0 + delta) - d_targ) / d_targ)}
OUT["kl_penalty_vs_trpo_quadratic"] = {"g_Finv_g": q, "per_d_targ": rel, "beta_formula": "beta = sqrt(g^T F^+ g / (2 d_targ))"}

with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in OUT if k not in ("adam_10_steps_random_batch",)}, ensure_ascii=False, indent=1)[:6000])
for lr, log in OUT["adam_10_steps_random_batch"]["runs"].items():
    e = log[-1]
    print("adam lr", lr, "last:", e)
