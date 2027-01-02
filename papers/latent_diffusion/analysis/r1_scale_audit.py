"""R1 (2027-01-02): 공개 잠재 확산 설정·코드의 잠재 배율 감사표. 값은 공개 저장소의 파일에서 옮긴 것(gh api로 해당 파일만 읽음, 실행 안 함)이고,
이 스크립트는 그 값에서 파생량(암시 표준편차 1/배율, 정규화하지 않았을 때의 SNR 증가 dB, 평균 이동량)을 계산한다. 학습·추론 없음.

각 항목: 저장소, 읽은 HEAD(단축 해시, 2027-01-02에 읽음), 파일, 값, 방식
  mult      : z <- scale * z (평균 이동 없음)
  affine    : z <- scale * (z - shift)
  per_chan  : 채널별 (z - mean_c) / std_c
실행: python r1_scale_audit.py"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent

# (이름, 저장소@HEAD, 파일, 방식, 배율, 평균 이동(shift 또는 없음), 오토인코더, 비고)
ROWS = [
    ("LDM 텍스트-이미지 1.45B (KL-f8)", "CompVis/latent-diffusion (이 폴더 repo/ a506df5)", "configs/latent-diffusion/txt2img-1p4B-eval.yaml:17", "mult", 0.18215, None, "KL-f8", "상수"),
    ("LDM LSUN-Churches (KL-f8)", "이 폴더 repo/ a506df5", "configs/latent-diffusion/lsun_churches-ldm-kl-8.yaml", "scale_by_std", None, None, "KL-f8", "첫 배치에서 1/std를 측정(ddpm.py)"),
    ("LDM ImageNet (VQ-f8)", "이 폴더 repo/ a506df5", "configs/latent-diffusion/cin-ldm-vq-f8.yaml", "none", 1.0, None, "VQ-f8", "배율 없음"),
    ("Retrieval-augmented 768x768", "이 폴더 repo/ a506df5", "configs/retrieval-augmented-diffusion/768x768.yaml", "mult", 0.22765929, None, "KL", "scale_by_std: false, 상수(유효숫자 8자리)"),
    ("Stable Diffusion v1", "CompVis/stable-diffusion@21f890f", "configs/stable-diffusion/v1-inference.yaml:17", "mult", 0.18215, None, "KL-f8", "LDM과 같은 상수"),
    ("Stable Video Diffusion", "Stability-AI/generative-models@e8cd657", "configs/inference/svd.yaml:4", "mult", 0.18215, None, "KL-f8 (시간 복호기 미세조정)", "SD v1 상수를 그대로 씀"),
    ("SDXL base", "Stability-AI/generative-models@e8cd657", "configs/inference/sd_xl_base.yaml:4", "mult", 0.13025, None, "KL-f8 (재학습)", "SD v1과 다른 상수"),
    ("DiT", "facebookresearch/DiT@ed81ce2", "train.py:203", "mult", 0.18215, None, "sd-vae-ft-ema/mse", "사후 표본(.sample())에 곱함"),
    ("SiT", "willisma/SiT@cbde832", "train.py:247, 303", "mult", 0.18215, None, "sd-vae-ft-*", "DiT와 같음"),
    ("PixArt-alpha", "PixArt-alpha/PixArt-alpha@cac2fd3", "train_scripts/train.py:78", "mult", None, None, "sd-vae", "config.scale_factor를 곱함(값은 설정 파일에서, 이번에 읽지 않음)"),
    ("SD3 (16채널)", "Stability-AI/sd3.5@8565799", "sd3_impls.py:275-282", "affine", 1.5305, 0.0609, "16채널 KL", "(z - 0.0609) * 1.5305"),
    ("FLUX.1 (16채널)", "black-forest-labs/flux@802fb47", "src/flux/util.py:326 외, modules/autoencoder.py:310", "affine", 0.3611, 0.1159, "16채널 KL", "scale * (z - shift), 다섯 변형 모두 같은 값"),
    ("CogVideoX-2B", "THUDM/CogVideo@7a1af71", "sat/configs/cogvideox_2b.yaml:2", "mult", 1.15258426, None, "3D KL", "곱셈인지 나눗셈인지는 복호 코드를 읽지 않아 확인 못 함"),
    ("CogVideoX-5B, 1.5-5B", "THUDM/CogVideo@7a1af71", "sat/configs/cogvideox_5b.yaml:2, cogvideox1.5_5b.yaml:2", "mult", 0.7, None, "3D KL", "2B와 다른 값. 방향 미확인"),
]
WAN_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
WAN_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]


def derive(row):
    name, repo, fp, mode, scale, shift, ae, note = row
    out = {"name": name, "repo": repo, "file": fp, "mode": mode, "scale": scale, "shift": shift, "autoencoder": ae, "note": note}
    if scale:
        std = 1.0 / scale
        out["implied_std"] = std
        out["snr_gain_db_without_scale"] = 20 * math.log10(std)   # 배율을 빼면 z의 분산이 std^2배라 SNR이 std^2배
        if shift is not None:
            out["shift_in_std_units"] = shift * scale
    return out


def main():
    R = {"rows": [derive(r) for r in ROWS]}
    R["wan21_per_channel"] = {
        "source": "Wan-Video/Wan2.1@9737cba wan/modules/vae.py:629-639 (16채널 mean, std 상수)",
        "std_min": min(WAN_STD), "std_max": max(WAN_STD), "std_mean": sum(WAN_STD) / 16,
        "abs_mean_over_std_max": max(abs(m) / s for m, s in zip(WAN_MEAN, WAN_STD)),
        "abs_mean_over_std_mean": sum(abs(m) / s for m, s in zip(WAN_MEAN, WAN_STD)) / 16,
        "max_over_min_std": max(WAN_STD) / min(WAN_STD),
    }
    R["not_checked"] = {"Stable Diffusion 2.x": "공식 저장소 Stability-AI/stablediffusion이 gh api에서 404(Not Found)라 설정을 읽지 못함",
                        "HunyuanVideo": "hyvideo/vae와 constants.py에서 배율 상수를 찾지 못함", "PixArt-alpha 값": "설정 파일을 읽지 않음"}
    (HERE / "r1_scale_audit_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    for r in R["rows"]:
        print(r["name"], r.get("scale"), round(r.get("implied_std", 0), 3), round(r.get("snr_gain_db_without_scale", 0), 1), r.get("shift_in_std_units"))
    print(R["wan21_per_channel"])


if __name__ == "__main__":
    main()
