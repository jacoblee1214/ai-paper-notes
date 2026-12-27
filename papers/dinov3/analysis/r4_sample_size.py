"""R4: 표 7 이항 표본 오차(`03` §8.2)의 표본 수 가정을 데이터셋 문서와 대조해 z를 다시 계산한다.

확인한 표본 수(2026-12-28)
  ImageNet val 50,000          -- 표준 크기(ILSVRC2012 val)
  ImageNet-V2 10,000           -- modestyachts/ImageNetV2 README: "three test sets with 10,000 new images each"
  ReaL 46,837                  -- google-research/reassessed-imagenet real.json을 세어 얻음: 50,000개 중 라벨 집합이 비어 있는 3,163개를 뺀 값
                                  (README: 빈 목록은 평가에서 제외하라는 뜻. 논문이 제외했는지는 명시하지 않음)
  ImageNet-R 30,000            -- hendrycks/imagenet-r README: "200 ImageNet classes resulting in 30,000 images"
  ImageNet-A 7,500             -- 문서에서 못 찾음(흔히 쓰이는 값, 미확인)
독립 이항 근사: z = (p1 - p2) / sqrt(p1(1-p1)/n + p2(1-p2)/n), 반폭 = 1.96 sqrt(p1(1-p1)/n). 표준 라이브러리만.
실행: python3 r4_sample_size.py   (analysis/ 폴더에서)
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = {  # 열: (DINOv3, SigLIP 2, 가정 n, 확인한 n)
    "ImageNet val": (88.4, 89.1, 50000, 50000),
    "ImageNet-V2": (81.4, 81.6, 10000, 10000),
    "ReaL": (90.4, 90.5, 50000, 46837),
    "ImageNet-R": (91.1, 92.2, 30000, 30000),
    "ImageNet-A": (86.9, 84.6, 7500, 7500),
}


def stats(a, b, n):
    p, q = a / 100, b / 100
    se = math.sqrt(p * (1 - p) / n + q * (1 - q) / n)
    return {"half_width_dinov3": 100 * 1.96 * math.sqrt(p * (1 - p) / n), "z": (p - q) / se}


def main():
    out = {}
    for k, (a, b, n0, n1) in ROWS.items():
        out[k] = {"n_assumed": n0, "n_checked": n1, "assumed": stats(a, b, n0), "checked": stats(a, b, n1)}
    # ReaL 라벨 없는 3,163개를 틀린 것으로 센 경우와 제외한 경우의 정확도 환산 차이는 크지 않다: 정확도 p는 어느 쪽이든 논문 값을 그대로 쓴다.
    (HERE / "r4_sample_size_results.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v["n_assumed"], v["n_checked"], round(v["assumed"]["half_width_dinov3"], 3), round(v["checked"]["half_width_dinov3"], 3),
              round(v["assumed"]["z"], 2), round(v["checked"]["z"], 2))


if __name__ == "__main__":
    main()
