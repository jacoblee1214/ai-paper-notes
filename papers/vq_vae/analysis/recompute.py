"""표 재계산과 산술 (VQ-VAE, arXiv:1711.00937). 학습·모의 실험 없음. 1초 미만, numpy·torch(minimal_impl 경유)만 쓴다.

결과: recompute_results.json
  A. 4.1절 비트/차원 비교(4.51, 4.67, 5.14)의 상대 차이와, 균일 사전 가정 아래 잠재 격자 비트율
  B. 4.2절 압축비와 DM-Lab 2단계 코드의 비트
  C. 4.3절 오디오 산술(하향표집, 잠재 길이, 초, 비트율)과 음소 정확도의 Wilson 구간(표본 수 가정별)
  D. 부록 A.1 EMA: 공식 초기화의 초기 과도항과 Laplace 평활의 효과
  E. 공식 구현의 손실 정규화가 식 (3)을 가우스 우도로 읽을 때 VQ 항에 주는 상대 가중
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import (DTYPE, compression_ratio, ema_init_sonnet, ema_init_sonnet_v2, ema_update_sonnet,
                          ema_update_sonnet_v2, nearest_code, rate_bits)

OUT = Path(__file__).with_name("recompute_results.json")


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def main():
    res = {}

    # A. 4.1절
    vae, vq, vimco = 4.51, 4.67, 5.14
    dims = 32 * 32 * 3
    A = {"bits_per_dim": {"VAE": vae, "VQ-VAE": vq, "VIMCO": vimco},
         "VQ_minus_VAE_bits_per_dim": round(vq - vae, 3),
         "VQ_over_VAE_pct": round(100 * (vq / vae - 1), 2),
         "VIMCO_over_VAE_pct": round(100 * (vimco / vae - 1), 2),
         "VQ_minus_VAE_nats_per_image": round((vq - vae) * dims * math.log(2), 1),
         "cifar10_latent_grid": "8x8x10 = 640 latents (3.2절)", "dims_per_image": dims}
    rates = {}
    for K in (128, 256, 512, 1024):
        bits = rate_bits(K, 640)
        rates[str(K)] = {"rate_bits": bits, "rate_bits_per_dim": round(bits / dims, 4),
                         "residual_bits_per_dim_if_4.67_includes_uniform_rate": round(vq - bits / dims, 4)}
    A["uniform_prior_rate_if_K_is"] = rates
    A["note"] = "논문은 이 비교의 K를 적지 않았다(3.2절 '8 x 8 x 10', 4.1절 'varying K'). 위 표는 K를 가정했을 때의 산술이다."
    res["A_cifar10_bits_per_dim"] = A

    # B. 4.2절
    B = {"imagenet_128": {"ratio": compression_ratio(128, 128, 3, 8, 32, 32, 1, 512), "bits_latent": rate_bits(512, 32 * 32),
                          "bits_pixels": 128 * 128 * 3 * 8, "paper_prints": 42.6},
         "dmlab_84_first_stage": {"ratio": compression_ratio(84, 84, 3, 8, 21, 21, 1, 512), "bits_latent": rate_bits(512, 21 * 21)},
         "dmlab_second_stage_bits": rate_bits(512, 3),
         "dmlab_second_stage_ratio_vs_84x84x3x8": 84 * 84 * 3 * 8 / rate_bits(512, 3),
         "float32_bits": 32}
    res["B_image_rates"] = B

    # C. 4.3절
    acc, base, n_ph = 0.493, 0.072, 41
    C = {"downsample_6_stride2": 2 ** 6, "prior_model_downsample": 128, "chunk_timesteps": 40960,
         "latent_steps_per_chunk": 40960 // 128, "chunk_seconds_at_16kHz": 40960 / 16000,
         "phoneme_experiment": {"downsample": 640, "latent_rate_hz_at_16kHz": 16000 / 640, "K": 128,
                                "bits_per_second": 25 * math.log2(128), "accuracy": acc, "majority_baseline": base,
                                "uniform_chance": 1 / n_ph,
                                "accuracy_over_majority": round(acc / base, 2), "accuracy_over_uniform": round(acc * n_ph, 1)},
         "wilson_95_if_frames_were_independent": {str(n): [round(x, 4) for x in wilson(acc, n)] for n in (1000, 10000, 100000)},
         "note": "프레임 수와 평가 분할(학습과 같은 자료인지)이 논문에 없다. 128x41 대응표를 같은 자료에서 맞췄다면 표본이 적을수록 정확도가 부풀려진다."}
    res["C_audio_and_phonemes"] = C

    # D. EMA
    g = 0.99
    D = {"gamma": g, "scope": "v1 브랜치(cd5b5fa)의 초기화. v2 브랜치(1c3b3e4)는 편향 제거 EMA라 과도항이 없다",
         "transient_formula": "e_t = mean + g^t/(1-g^t) * e0 / n_i  (N0=0, m0=e0, 평활 없음)",
         "transient_multiplier_of_e0_over_n": {str(t): round(g ** t / (1 - g ** t), 4) for t in (1, 2, 5, 10, 25, 50, 69, 100, 200, 460)},
         "t_when_multiplier_is_1": round(math.log(2) / -math.log(g), 2),
         "t_when_multiplier_is_0.01": round(math.log(0.01 / 1.01) / math.log(g), 1)}
    e0 = torch.tensor([[0., 0.], [10., 0.], [0., 10.], [40., 40.]], dtype=DTYPE) + 0.5
    z = torch.tensor([[0.5, 0.2], [0.3, 0.4], [10.4, 0.3], [0.2, 10.5], [0.6, 0.5], [10.1, 0.2]], dtype=DTYPE)
    s = ema_update_sonnet(ema_init_sonnet(e0), z, g)
    counts = torch.bincount(nearest_code(z, e0), minlength=4).tolist()
    D["first_update_example"] = {"assignment_counts": counts,
                                 "|e1|/|e0| per code": [round(float(s.e[i].norm() / e0[i].norm()), 1) for i in range(4)],
                                 "unused_code_prediction_g_over_eps": g / 1e-5}
    s2 = ema_update_sonnet_v2(ema_init_sonnet_v2(e0), z, g)
    D["first_update_example_v2_branch"] = {"|e1| per code (v2: 숨은 값 0에서 시작, 1-g^t로 편향 제거)": [round(float(s2.e[i].norm()), 4) for i in range(4)],
                                           "군집 평균 노름(코드 0-2)": [round(float(z[nearest_code(z, e0) == i].mean(0).norm()), 4) for i in range(3)]}
    res["D_ema"] = D

    # E. 손실 정규화
    d_cifar, D_emb, N_lat = 32 * 32 * 3, 64, 8 * 8
    res["E_loss_normalisation"] = {
        "official_vq_terms": "mean over N*D elements",
        "paper_vq_terms": "sum over D, mean over N (3.2절)",
        "official_recon": "mse mean over d elements / data_variance (예제 노트북)",
        "gaussian_reading": "code_loss * d/2 = -log p(x|z_q)[sigma^2=data_var, 상수 제외] + (d/(2D)) * [codebook + beta*commit] (paper 정규화)",
        "relative_weight_of_vq_terms_d_over_2D": d_cifar / (2 * D_emb),
        "cifar10_notebook": {"d": d_cifar, "D": D_emb, "N_latents": N_lat, "beta": 0.25}}

    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False)[:3500])


if __name__ == "__main__":
    main()
