"""05 A3: RoPE가 있는 GQA를 같은 캐시 크기의 MLA로 쓸 수 있는가 (TransMLA arXiv:2502.07864 §4, 부록 A.3의 문장 확인).
작은 고정 시드 텐서(CPU, float64, 차원 <= 64, 길이 <= 64), 가중치 갱신 없음. 실행: python3 gqa_rope_mla_check.py (analysis/ 안에서)

(T1) 잠재 벡터 c = [k_1 ... k_G](키 조각 G개, 각 d차원)에 d차원 RoPE를 블록마다 걸어 캐시에 저장하고(RoPE를 잠재에 직접),
     W^UK를 그룹 선택 행렬로 두면 GQA+RoPE와 점수가 정확히 같다. 캐시 원소 수 2 G d는 GQA와 같다.
(T2) 같은 구조에서 W^UK가 일반 행렬이면 (R(t)q)^T W^UK R_blk(j) c = q^T R(t)^T W^UK R_blk(j) c가 q^T R(j-t) W^UK c와 달라 점수가
     상대 위치(j - t)만의 함수가 아니게 된다(RoPE의 상대 위치 성질이 깨진다).
(T3) DeepSeek식 분리 RoPE(위치 항은 모든 head가 공유하는 키 하나 k^R_j, 내용 항은 위치와 무관)는 G >= 2 그룹의 GQA+RoPE를
     d_R < G*d로는 표현하지 못한다: 한 주파수에서 두 head의 위치 항 비율이 분리 RoPE에서는 토큰 j와 무관해야 하는데
     GQA+RoPE에서는 키 조각의 비율이라 j에 따라 변한다. 그 비율의 변동을 잰다.
"""
import json
from pathlib import Path

import torch

from minimal_impl import apply_rope, rope_theta

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
res = {}
gen = torch.Generator().manual_seed(20261227)
r = lambda *s: torch.randn(*s, generator=gen)

H, G, d, N, D = 4, 2, 8, 24, 32   # head, 그룹, head 차원, 길이, 모델 차원
pos = torch.arange(N)
x = r(N, D)
w_q, w_k = r(H * d, D) / D**0.5, r(G * d, D) / D**0.5

q = (x @ w_q.T).view(N, H, d)
k = (x @ w_k.T).view(N, G, d)
q_rot = torch.stack([apply_rope(q[:, i], pos) for i in range(H)], dim=1)        # (N, H, d)
k_rot = torch.stack([apply_rope(k[:, g], pos) for g in range(G)], dim=1)        # (N, G, d)
gqa = torch.stack([q_rot[:, i] @ k_rot[:, i // (H // G)].T for i in range(H)])  # (H, N, N)

# (T1) 캐시에는 RoPE를 건 잠재 c~_j = [R(j) k_1; ...; R(j) k_G]를 저장. 질의는 W^UK_i^T q~_i (선택 행렬이라 R이 교환)
c_tilde = k_rot.reshape(N, G * d)
uk = torch.zeros(H, d, G * d)
for i in range(H):
    g = i // (H // G)
    uk[i, :, g * d:(g + 1) * d] = torch.eye(d)
mla_sel = torch.stack([(q_rot[:, i] @ uk[i]) @ c_tilde.T for i in range(H)])
res["T1_latent_rope_selection_matrix_max_abs_err"] = float((gqa - mla_sel).abs().max())
res["T1_cache_elems_per_token_k_part"] = {"gqa": G * d, "mla_latent": G * d}

# (T2) 일반 W^UK(d x G d)이면 RoPE가 잠재에서 W^UK와 교환하지 않는다. 원래 정의(키 = R(j) W^UK c_j)와
#      "RoPE를 건 잠재를 캐시, 질의 쪽에 W^UK^T"는 점수가 다르고, 후자는 상대 위치 함수가 아니다.
c = r(N, G * d)
uk_gen = r(d, G * d) / (G * d) ** 0.5
qa = r(N, d)
direct = apply_rope(qa, pos) @ apply_rope(c @ uk_gen.T, pos).T                  # 올바른 정의(점수는 상대 위치만의 함수)
c_rot_block = torch.cat([apply_rope(c[:, g * d:(g + 1) * d], pos) for g in range(G)], dim=1)
absorbed_wrong = (apply_rope(qa, pos) @ uk_gen) @ c_rot_block.T                  # 질의에 R(t), 잠재에 블록 R(j)를 걸고 W^UK를 질의 쪽으로 흡수
res["T2_generic_UK_latent_rope_vs_true_max_abs_diff"] = float((direct - absorbed_wrong).abs().max())
res["T2_generic_UK_latent_rope_relative_diff"] = float((direct - absorbed_wrong).norm() / direct.norm())
# 상대 위치 성질: 같은 내용을 위치만 s 옮긴 두 쌍의 점수 비교(올바른 정의는 같고, 잠재 RoPE 흡수는 다르다)
s = 5
qa1, c1 = qa[0:1], c[0:1]
def sc_direct(pt, pj): return float((apply_rope(qa1, torch.tensor([pt])) @ apply_rope(c1 @ uk_gen.T, torch.tensor([pj])).T)[0, 0])
def sc_abs(pt, pj):
    cb = torch.cat([apply_rope(c1[:, g * d:(g + 1) * d], torch.tensor([pj])) for g in range(G)], dim=1)
    return float(((apply_rope(qa1, torch.tensor([pt])) @ uk_gen) @ cb.T)[0, 0])
res["T2_shift_invariance_direct_true"] = abs(sc_direct(3, 9) - sc_direct(3 + s, 9 + s))
res["T2_shift_invariance_latent_rope_absorbed"] = abs(sc_abs(3, 9) - sc_abs(3 + s, 9 + s))

# (T3) 분리 RoPE 대 GQA+RoPE: 같은 주파수 f에서 두 head(서로 다른 그룹)의 복소 위치 계수 비
#      GQA+RoPE: c_{i,f}(t,j) = conj(q_{i,f}(t)) * k_{g(i),f}(j)  -> 비 = (q_{i,f}/q_{i',f})(t) * (k_{g,f}/k_{g',f})(j)
#      분리 RoPE: c_{i,f}(t,j) = conj(q^R_{i,f}(t)) * k^R_f(j)    -> 비 = (q^R_{i,f}/q^R_{i',f})(t), j에 무관
cplx = lambda v: torch.complex(v[..., 0::2], v[..., 1::2])
kk = cplx(k)                       # (N, G, d/2)
ratio_j = (kk[:, 0, :] / kk[:, 1, :])   # 그룹 0과 1의 키 조각 비, 토큰 j마다
res["T3_gqa_rope_group_key_ratio_std_over_tokens_mean_over_freqs"] = float(ratio_j.abs().std(dim=0).mean())
res["T3_decoupled_rope_ratio_dependence_on_j"] = 0.0   # 정의상 head 질의 비만 남고 j에 무관
res["_note"] = ("T3은 구성 불가의 필요조건 점검(비가 j에 따라 변함)이고 증명이 아니다. 같은 캐시 예산에서 GQA+RoPE를 분리 RoPE MLA로 쓰려면 "
                "위치 항 키가 G개 필요하므로 d_R >= G*d_rotated이고 캐시가 늘어난다.")
Path(__file__).with_name("gqa_rope_mla_check_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
