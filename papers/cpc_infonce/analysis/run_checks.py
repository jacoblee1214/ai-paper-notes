"""03_analysis.md의 수치를 만든다(정확한 기댓값, 표본 추출 없음, 학습 없음). 실행: python3 run_checks.py -> results.json"""
import json
import math
from pathlib import Path

import torch

import minimal_impl as mi

torch.set_num_threads(1)
out = {}

# 1. 최적 비판자의 하한 log N - L_N 대 N (노이즈 채널 K=3, eps 0.05/0.2/0.5 와 K=8)
rows = []
for K, eps in [(3, 0.05), (3, 0.2), (3, 0.5), (8, 0.1)]:
    P = mi.noisy_channel_joint(K, eps)
    I = mi.mutual_information(P)
    Fopt = mi.optimal_critic(P)
    Ns = [1, 2, 3, 4, 6, 8, 16, 32, 64, 128] if K == 3 else [1, 2, 3, 4, 5, 6, 8, 10]
    for N in Ns:
        L = mi.exact_infonce_loss_types(P, Fopt, N).item()
        rows.append({"K": K, "eps": eps, "I": I, "N": N, "L_opt": L, "bound": math.log(N) - L,
                     "gap_to_I": I - (math.log(N) - L), "log_N": math.log(N)})
out["bound_vs_N"] = rows

# 2. 포화: x = c, K개 기호. 닫힌 식(이항) 대 N
sat = []
for K in [4, 16, 256, 2 ** 20]:
    for N in [4, 16, 64, 256]:
        L = mi.deterministic_channel_loss(K, N)
        sat.append({"K": K, "I": math.log(K), "N": N, "log_N": math.log(N), "L_opt": L, "bound": math.log(N) - L})
out["saturation"] = sat
# 닫힌 식과 전체 열거가 같은 값
chk = []
for K, N in [(4, 5), (3, 6), (5, 4)]:
    P = mi.noisy_channel_joint(K, 0.0)
    e = mi.exact_infonce_loss(P, mi.optimal_critic(P), N).item()
    chk.append({"K": K, "N": N, "enumerated": e, "closed_form": mi.deterministic_channel_loss(K, N), "abs_diff": abs(e - mi.deterministic_channel_loss(K, N))})
out["closed_form_vs_enumeration"] = chk

# 3. 부록 유도 단계별 값
chain = []
for K, eps in [(4, 0.3), (3, 0.2)]:
    P = mi.noisy_channel_joint(K, eps)
    for N in [2, 3, 5]:
        d = mi.appendix_chain(P, N)
        d.update({"K": K, "eps": eps})
        chain.append(d)
out["appendix_chain"] = chain

# 4. 식 (14)-(15) 부호
g = torch.Generator().manual_seed(42)
P = mi.make_joint(torch.rand(3, 3, generator=g, dtype=mi.DT) + 0.05)
Fc = 1.5 * torch.randn(3, 3, generator=g, dtype=mi.DT)
out["eq14_15"] = [dict(N=N, **mi.mine_pieces(P, Fc, N), minus_L=-mi.exact_infonce_loss(P, Fc, N).item()) for N in (2, 3, 4, 5)]

# 5. 임의 비판자의 격차: 시드 고정 무작위 비판자 vs 최적 (한 결합분포, N=4)
P = mi.noisy_channel_joint(4, 0.3)
I = mi.mutual_information(P)
rows = [{"critic": "optimal", "bound": 0.0}]
rows = []
for name, Fc in [("optimal f*", mi.optimal_critic(P))] + [
    (f"f* + noise(sd={s})", mi.optimal_critic(P) + s * torch.randn(4, 4, generator=torch.Generator().manual_seed(7), dtype=mi.DT))
    for s in (0.25, 0.5, 1.0)
] + [("constant", torch.zeros(4, 4, dtype=mi.DT)), ("f* * 0.5 (너무 평평)", 0.5 * mi.optimal_critic(P)), ("f* * 2 (너무 뾰족)", 2 * mi.optimal_critic(P))]:
    L = mi.exact_infonce_loss(P, Fc, 4).item()
    rows.append({"critic": name, "L": L, "bound": math.log(4) - L, "I": I})
out["critic_quality_N4"] = rows

# 6. 데이터 처리: 합치기
P = mi.make_joint(torch.rand(3, 4, generator=torch.Generator().manual_seed(21), dtype=mi.DT) + 0.05)
Q = mi.coarsen(P, [0, 0, 1, 1], 2)
out["coarsen"] = {"I_x": mi.mutual_information(P), "I_gx": mi.mutual_information(Q),
                  "bound4_x": mi.infonce_bound(P, mi.optimal_critic(P), 4),
                  "bound4_gx": mi.infonce_bound(Q, mi.optimal_critic(Q), 4)}

Path("results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for r in out["bound_vs_N"]:
    print(r["K"], r["eps"], r["N"], round(r["bound"], 4), round(r["I"], 4))
for r in out["saturation"]:
    print("sat", r["K"], r["N"], round(r["bound"], 4), round(r["log_N"], 4), round(r["I"], 3))
for r in out["critic_quality_N4"]: print(r)
print(out["coarsen"])
for r in out["eq14_15"]: print(r)
