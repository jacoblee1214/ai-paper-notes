"""논문 표의 수치를 닫힌 식 산술로 검산한다(학습·추론 없음). 결과: arith_results.json

1. 표 4d의 FLOPs 차이를 디코더 MAC 산술로 설명할 수 있는가 (영상 면적 A를 최소제곱으로 적합)
2. 표 4a의 마스크 어텐션 FLOPs 차이(213G 대 226G)를 중간 층 마스크 예측 9번으로 설명할 수 있는가
3. 점 손실(표 5)의 메모리: 마스크 손실 텐서 산술이 18GB 대 6GB를 설명하는가
4. K = 12544점 표본 평균의 상대 표준오차(닫힌 식)
"""
import json
import math
from pathlib import Path

import torch

from minimal_impl import mask_loss_bytes, point_loss_bytes, sample_mean_relative_se

C, Q, LAYERS = 256, 100, 9  # 공식 설정: 은닉 256, 질의 100, 디코더 9층 (논문 §4.1, 4.2)
OUT = Path(__file__).with_name("arith_results.json")


def layer_macs(pixels):
    """교차 어텐션 한 층의 곱셈-덧셈 수: K, V 사영 2*HW*C^2 + QK^T Q*HW*C + AV Q*HW*C (질의 쪽 사영은 HW와 무관해 뺀다)."""
    return pixels * (2 * C * C + 2 * Q * C)


def decoder_macs(area, schedule):
    """schedule: 층마다 쓰는 해상도 분모의 목록(예 [32,16,8]*3)을 면적 area에서 센 MAC 합."""
    return sum(layer_macs(area / (s * s)) for s in schedule)


SCHEDULES = {
    "single_1/32": [32] * LAYERS,
    "single_1/16": [16] * LAYERS,
    "single_1/8": [8] * LAYERS,
    "efficient_ms": [32, 16, 8] * 3,
    "naive_ms": None,  # 층마다 세 해상도를 이어 붙여 모두 사용
}


def macs_of(area, name):
    if name == "naive_ms":
        return LAYERS * layer_macs(area * (1 / 32**2 + 1 / 16**2 + 1 / 8**2))
    return decoder_macs(area, SCHEDULES[name])


# 표 4d (COCO 인스턴스, FLOPs G). 논문 값.
TABLE_4D = {"single_1/32": 218, "single_1/16": 222, "single_1/8": 239, "naive_ms": 247, "efficient_ms": 226}


def fit_area():
    names = [n for n in TABLE_4D if n != "single_1/32"]
    base = macs_of(1.0, "single_1/32")
    x = torch.tensor([(macs_of(1.0, n) - base) / 1e9 for n in names], dtype=torch.float64)  # G MAC per 단위 면적
    y = torch.tensor([TABLE_4D[n] - TABLE_4D["single_1/32"] for n in names], dtype=torch.float64)
    area = (x @ y / (x @ x)).item()  # y = area * x 의 최소제곱
    pred = (area * x).tolist()
    return area, dict(zip(names, zip(y.tolist(), pred)))


def main():
    res = {"assumptions": {"C": C, "queries": Q, "decoder_layers": LAYERS,
                           "note": "FLOPs를 곱셈-덧셈(MAC) 수로 읽는다(detectron2/fvcore 관례). 질의 쪽 사영과 FFN은 해상도와 무관해 차이에서 상쇄된다."}}

    area, cmp = fit_area()
    res["flops_4d"] = {
        "fitted_image_area_px": area,
        "fitted_equivalent_side_px": math.sqrt(area),
        "table_vs_model_delta_G": {n: {"paper": a, "model": round(b, 2)} for n, (a, b) in cmp.items()},
        "reference_800x1333_area": 800 * 1333,
        "single_1/32_decoder_cross_attn_G": macs_of(area, "single_1/32") / 1e9,
    }
    res["flops_4d"]["relative_error"] = {n: round((b - a) / a, 3) for n, (a, b) in cmp.items()}

    # 표 4a: 마스크 어텐션을 빼면 FLOPs가 213G로 줄어든다. 가림 자체는 곱셈이 아니므로 중간 층 마스크 예측을
    # 추론에서 생략해서일 수 있다. 9번 x (Q*C*HW_{1/4}) MAC.
    head_macs = LAYERS * Q * C * (area / 16)
    res["flops_4a"] = {
        "paper_delta_G": 226 - 213,
        "nine_intermediate_mask_heads_G": head_macs / 1e9,
        "interpretation": "면적은 표 4d의 네 차이로만 적합했고(모수 1개), 이 값은 적합에 쓰지 않은 표본 밖 예측이다. 9번의 중간 마스크 예측 MAC이 12.8G로 표 4a의 13G와 맞는다. 즉 213G 행은 중간 층 마스크 예측을 추론에서 생략한 계산량으로 읽힌다(논문은 이를 적지 않음, 가설)",
    }

    # 표 5: 18GB(마스크 손실) 대 6GB(점 손실). 손실이 보관하는 텐서만 센다.
    mem = {}
    for hw_name, H in {"quarter_256": 256, "full_1024": 1024}.items():
        for M in (10, 20, 30):
            full = mask_loss_bytes(M, H, H, 10)
            pts = point_loss_bytes(M, 12544, 10)
            mem[f"{hw_name}_M{M}"] = {"mask_loss_GB": round(full / 1e9, 3), "point_loss_GB": round(pts / 1e9, 4),
                                       "ratio": round(full / pts, 2)}
    claimed_saving = 18e9 - 6e9
    res["memory_table5"] = {
        "scenarios_GB": mem,
        "paper_saving_GB": 12,
        "tensors_needed_for_12GB_at_1024sq": claimed_saving / (1024 * 1024 * 10 * 4),
        "interpretation": "마스크 수 x 층당 보관 텐서 수 = 이 값이어야 12GB가 된다. 정답 마스크와 질의 100개 전체를 다루는 항을 더하면 닿을 수 있으나 코드를 실행하지 않아 확인하지 못함",
    }

    # 점 표본 평균의 상대 표준오차: 마스크 로짓이 N(0, 3^2)인 256x256 장의 픽셀별 BCE 값(정답 = 부호)에서 닫힌 식
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(256, 256, generator=g) * 3
    bce = torch.nn.functional.softplus(-logits.abs())  # 정답이 부호와 일치하는 마스크의 픽셀 BCE
    bce_wrong = torch.nn.functional.softplus(-logits.abs()) + logits.abs() * (torch.rand(256, 256, generator=g) < 0.1)
    res["point_sampling_se"] = {
        "K": 12544, "pixels": 256 * 256, "sampled_fraction": 12544 / 65536,
        "rel_se_uniform_bce_confident": sample_mean_relative_se(bce, 12544),
        "rel_se_uniform_bce_10pct_wrong": sample_mean_relative_se(bce_wrong, 12544),
        "note": "복원 추출 가정의 상한. 비복원이면 유한 모집단 보정(1-K/N)이 더해져 더 작다. 합성 로짓이라 실제 값이 아니라 자릿수 확인용.",
    }
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
