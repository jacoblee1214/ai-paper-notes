"""vit_concept_circuits 결정적 재계산 (numpy, scipy). 모델 실행·합성 몬테카를로 없음.
S1 표 1, S2 표 2(Wilson·비짝 z), S3 CLT 크기·메모리·에폭, S4 공동 활성 정의 차이(고정 소배열),
S5 무작위 방향 귀무(Beta 분위수)에서 우연히 큰 간선 가중치의 크기.
"""
import json, math, os
import numpy as np
from scipy import stats

OUT = {}

def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

# ---- S1 표 1 (논문 표 1)
t1 = {
    "CLIP": dict(original=.60, random=.66, ours=.22, raw=.48, coact=.50),
    "DINO": dict(original=.76, random=.73, ours=.62, raw=.67, coact=.72),
    "ViT": dict(original=.70, random=.66, ours=.44, raw=.60, coact=.62),
}
s1 = {}
for m, r in t1.items():
    row = {}
    for k in ("random", "ours", "raw", "coact"):
        row[k] = dict(
            delta_vs_original=round(r[k] - r["original"], 3),
            rel_vs_original=round((r[k] - r["original"]) / r["original"], 3),
            delta_vs_random=round(r[k] - r["random"], 3),
        )
    s1[m] = row
OUT["S1_table1"] = s1
# 가정: 50개 클래스 x 50장 = 2500장. 비짝 이항 표준오차(표본 오차만, 클래스 군집 제외)
n = 2500
OUT["S1_se_binomial_n2500"] = {m: round(math.sqrt(r["original"] * (1 - r["original"]) / n), 4) for m, r in t1.items()}
OUT["S1_note"] = "n=2500은 가정(논문은 클래스당 이미지 수를 적지 않음). 짝 비교·클래스 군집은 원자료 없이 불가."

# ---- S2 표 2
t2 = {"Original": (.98, .48), "SpLiCE": (.97, .60), "SAE": (.99, .53), "BatchTopKSAE": (.97, .56), "Random": (1.00, .22), "Ours": (.95, .71)}
splits = {"test_n642": 642, "val_n133": 133}
s2 = {"abstract_11_0_is": "Ours 0.71 - SpLiCE 0.60 = 0.11 (절대 pp). 상대는 %.1f 퍼센트" % (100 * (.71 / .60 - 1)),
      "gain_vs_original_pp": {k: round(v[1] - .48, 2) for k, v in t2.items()},
      "relative_gain_ours_vs_original_pct": round(100 * (.71 / .48 - 1), 1)}
for name, nn in splits.items():
    blk = {}
    for k, v in t2.items():
        kk = round(v[1] * nn)
        lo, hi = wilson(kk, nn)
        blk[k] = dict(p=v[1], wilson95=[round(lo, 3), round(hi, 3)])
    zs = {}
    for other in ("SpLiCE", "SAE", "BatchTopKSAE", "Original"):
        p1, p2 = .71, t2[other][1]
        se = math.sqrt(p1 * (1 - p1) / nn + p2 * (1 - p2) / nn)
        z = (p1 - p2) / se
        zs[other] = dict(diff=round(p1 - p2, 3), z=round(z, 2), p_two_sided=round(2 * stats.norm.sf(abs(z)), 5))
    s2[name] = dict(worst_group=blk, ours_vs=zs)
OUT["S2_table2"] = s2
OUT["S2_note"] = "Waterbirds 표준 분할(웹 확인): test 2255/2255/642/642, val 467/466/133/133. 논문은 분할을 적지 않음. 비짝 z(같은 이미지 짝 비교 불가)."

# ---- S3 크기·메모리·에폭 (모두 산술)
d, f, L = 768, 6144, 12
enc = L * d * f
n_dec = sum(L - i for i in range(L))
dec = n_dec * d * f
vit_b32_mlp = L * 2 * d * 3072
vit_b32_total = 87.8e6  # 대략(참고값, HF clip vision B/32 약 88M)
S3 = dict(
    encoder_params=enc, n_decoder_matrices=n_dec, decoder_params=dec, clt_params=enc + dec,
    clt_over_vit_b32_mlp=round((enc + dec) / vit_b32_mlp, 2),
    features_total=L * f,
    dense_edge_matrix_float32_GB=round((L * f) ** 2 * 4 / 1e9, 1),
    nonzero_block_fraction=round(66 / 144, 3),
    nb_dataset_hidden_float32_GB=round(50000 * 50 * L * f * 4 / 1e9, 1),
    nb_embeddings_float32_GB=round(50000 * 50 * L * d * 4 / 1e9, 1),
    nb_three_dense_NxN_GB=round(3 * (L * f) ** 2 * 4 / 1e9, 1),
    epochs_over_val_B32=round(250e6 / (50000 * 50), 1),
    epochs_over_train_B32=round(250e6 / (1281167 * 50), 2),
    epochs_over_train_B16=round(250e6 / (1281167 * 197), 2),
)
OUT["S3_sizes"] = S3

# ---- S4 공동 활성 정의: 식 (3) 결합확률 vs 공개 노트북의 N_st/N_t (조건부)
# 고정 소배열: 소스 3개(u1..u3)가 목표 2개(v1,v2)로 가는 가중치 w, 활성 횟수 N, N_st
w = np.array([[1.0, 0.2], [0.6, 0.9], [0.5, 0.5]])           # (source, target)
N = 1000.0
N_s = np.array([200., 50., 400.])
N_t = np.array([500., 20.])                                   # v2가 드문 목표
N_st = np.array([[150., 10.], [40., 12.], [180., 8.]])
joint = N_st / N
cond = N_st / N_t[None, :]
w_joint = w * joint
w_cond = w * cond
F = [0, 1]                                                    # 프런티어 = 두 목표
s_joint = w_joint[:, F].sum(1)
s_cond = w_cond[:, F].sum(1)
OUT["S4_coact_definition"] = dict(
    s_joint=s_joint.round(4).tolist(), s_cond=s_cond.round(4).tolist(),
    rank_joint=(np.argsort(-s_joint)).tolist(), rank_cond=(np.argsort(-s_cond)).tolist(),
    per_target_rank_same=bool(all((np.argsort(-w_joint[:, j]) == np.argsort(-w_cond[:, j])).all() for j in F)),
    note="한 목표 안의 소스 순위는 같고(열 스케일), 알고리즘 1의 프런티어 합 s(u)에서만 순위가 갈릴 수 있음. N_t=0이면 0/0=NaN.")
# N_t=0 시 NaN
with np.errstate(all="ignore"):
    OUT["S4_zero_division"] = str(np.float32(0) / np.float32(0))

# ---- S5 무작위 방향 귀무: 단위 벡터 쌍의 cos^2 ~ Beta(1/2,(d-1)/2). N개 후보 중 최댓값의 기대 수준
def max_abs_cos(N, d=768, k=1):
    # k개 단위 무작위 벡터의 합과 단위 벡터의 내적 ~ 근사 N(0, k/d). 극값 분위수 1-1/(2N)(양측 |.|)
    sd = math.sqrt(k / d)
    return sd * stats.norm.isf(1 / (2 * N))
def exact_q(N, d=768):
    # k=1 정확값: P(|c|>x)=1/N 인 x (Beta)
    x2 = stats.beta.isf(1 / N, 0.5, (d - 1) / 2)
    return math.sqrt(x2)
s5 = {}
for L_t in (3, 6, 11):
    Nc = L_t * 6144
    s5[f"target_layer_{L_t}"] = dict(n_candidates=Nc,
        exact_k1=round(exact_q(Nc), 4),
        gauss_k1=round(max_abs_cos(Nc), 4),
        gauss_k_eq_layers=round(max_abs_cos(Nc, k=L_t), 4))
OUT["S5_random_direction_null"] = s5
OUT["S5_note"] = "무작위 단위 방향 가정(훈련된 디코더·인코더에는 그대로 안 맞음). 우연히 나올 최대 가중치의 규모 참고용. 두 번째 항은 합산 디코더 k개(독립 가정)."

json.dump(OUT, open(os.path.join(os.path.dirname(__file__), "recompute_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False))
