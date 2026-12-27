"""R5: 공식 설정(YAML)의 학습률·Gram 손실 가중·지역 DINO 손실 가중 스케줄을 함수대로 펼쳐 스텝별 값으로 확인한다(`04` D3, D5).

공식 코드는 실행하지 않는다. `linear_warmup_cosine_decay`(dinov3/train/cosine_lr_scheduler.py)의 정의를 numpy로 옮기고,
설정값은 YAML에서 읽은 숫자를 아래 CONFIG에 적었다(epochs, OFFICIAL_EPOCH_LENGTH, 스케줄 필드).
실행: python3 r5_schedules.py   (analysis/ 폴더에서, numpy만)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def lwcd(start, peak, end, warmup, total, cosine=None):
    linear = np.linspace(start, peak, warmup, endpoint=False)
    if cosine is None:
        cosine = total - warmup
    c = (np.cos(np.linspace(0, np.pi, cosine)) + 1) / 2
    c = (peak - end) * c + end
    rem = total - cosine - warmup
    assert rem >= 0
    return np.concatenate([linear, c, np.full((rem,), end)])


E = 1000  # OFFICIAL_EPOCH_LENGTH (두 YAML 모두 1000)
CONFIG = {
    "gram_anchor": {"epochs": 1200,  # dinov3_vit7b16_gram_anchor.yaml
                    "gram_w": dict(start=0, peak=0, end=2.0, warmup=1000 * E, cosine=1 * E),
                    "local_dino_w": dict(start=1, peak=1, end=0.5, warmup=1000 * E, cosine=1 * E),
                    "lr_unscaled": dict(start=0, peak=3.0e-5, end=3.0e-5, warmup=100 * E, cosine=None)},
    "high_res_adapt": {"epochs": 30,  # dinov3_vit7b16_high_res_adapt.yaml
                       "gram_w": dict(start=1.5, peak=1.5, end=1.5, warmup=0, cosine=0),
                       "local_dino_w": dict(start=0.5, peak=0.5, end=0.5, warmup=0, cosine=0),
                       "lr_unscaled": dict(start=0, peak=0, end=1.25e-5, warmup=0, cosine=10 * E)},
}


def probe(arr, idx):
    return {str(i): float(arr[i]) for i in idx if i < len(arr)}


def main():
    out = {}
    for stage, c in CONFIG.items():
        total = c["epochs"] * E
        res = {"total_iterations": total}
        for k in ("gram_w", "local_dino_w", "lr_unscaled"):
            p = c[k]
            a = lwcd(p["start"], p["peak"], p["end"], p["warmup"], total, p["cosine"])
            assert len(a) == total
            res[k] = {"len": len(a), "min": float(a.min()), "max": float(a.max())}
            if stage == "gram_anchor" and k in ("gram_w", "local_dino_w"):
                res[k]["values"] = probe(a, [0, 999_999, 1_000_000, 1_000_001, 1_000_250, 1_000_500, 1_000_998, 1_000_999,
                                               1_001_000, 1_010_000, 1_199_999])
                res[k]["first_iter_at_end_value"] = int(np.argmax(np.isclose(a, p["end"], atol=1e-12))) if p["end"] != p["start"] else None
                res[k]["iters_at_end_value"] = int(np.isclose(a, p["end"], atol=1e-12).sum())
            if stage == "gram_anchor" and k == "lr_unscaled":
                res[k]["values"] = probe(a, [0, 50_000, 99_999, 100_000, 1_199_999])
            if stage == "high_res_adapt":
                res[k]["values"] = probe(a, [0, 1, 2_500, 5_000, 7_500, 9_998, 9_999, 10_000, 10_001, 20_000, 29_999])
                if k == "lr_unscaled":
                    res[k]["iters_at_end_value"] = int(np.isclose(a, p["end"], atol=1e-15).sum())
                    res[k]["first_iter_at_end_value"] = int(np.argmax(np.isclose(a, p["end"], atol=1e-15)))
                    res[k]["frac_of_end_at_1000_2000_5000_10000"] = {str(i): float(a[i] / p["end"]) for i in (1000, 2000, 5000, 10000)}
        out[stage] = res
    # Gram 교사 갱신 시점(train.py: (it+1) >= it_first_update 이고 (it+1) % update_frequency == 0, 최대 max_updates번)
    ups, n = [], 0
    for it in range(0, 1_200_000):
        if (it + 1) >= 1_010_000 and (it + 1) % 10_000 == 0 and n < 3:
            ups.append(it + 1)
            n += 1
    out["gram_teacher_update_iters"] = ups
    (HERE / "r5_schedules_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
