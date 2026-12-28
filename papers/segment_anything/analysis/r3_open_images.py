"""R3: SA-1B 대 Open Images 규모 비율("영상 11배, 마스크 400배, 영상당 마스크 36배", 논문 §5)을 Open Images 공식 정확한 수로 다시 계산한다.

입력(2026-12-28에 공식 통계 페이지 https://storage.googleapis.com/openimages/web/factsfigures_v7.html 의 Table 3에서 옮김):
  Open Images V7 인스턴스 분할 마스크: 학습 944,037장 2,686,666개, 검증 13,524장 24,730개, 시험 40,386장 74,102개.
  V5 이후 마스크 수치는 같다(V5, V6 페이지에서도 "2.8M object instances in 350 classes").
SA-1B는 논문 그림 6 범례 값(영상 11M, 마스크 1,129M)을 그대로 쓴다. 이 값 자체의 정밀도는 여기서 확인하지 못한다.
실행: python r3_open_images.py -> r3_open_images_results.json
"""
import json
from pathlib import Path

OUT = Path(__file__).with_name("r3_open_images_results.json")

SA_IMAGES, SA_MASKS = 11e6, 1129e6
splits = {"train": (944_037, 2_686_666), "val": (13_524, 24_730), "test": (40_386, 74_102)}
tot_img = sum(v[0] for v in splits.values())
tot_mask = sum(v[1] for v in splits.values())
variants = {
    "그림 6 범례(영상 1M, 마스크 2.7M, 반올림)": (1e6, 2.7e6),
    "학습 분할만(944,037장, 2,686,666개)": splits["train"],
    "세 분할 합(%d장, %d개)" % (tot_img, tot_mask): (tot_img, tot_mask),
}
res = {"sa1b": dict(images=SA_IMAGES, masks=SA_MASKS, masks_per_image=SA_MASKS / SA_IMAGES), "splits": splits,
       "source": "https://storage.googleapis.com/openimages/web/factsfigures_v7.html Table 3 (2026-12-28 접속)", "variants": {}}
for name, (im, mk) in variants.items():
    res["variants"][name] = dict(open_images_images=im, open_images_masks=mk, masks_per_image=mk / im,
                                 images_ratio=SA_IMAGES / im, masks_ratio=SA_MASKS / mk,
                                 masks_per_image_ratio=(SA_MASKS / SA_IMAGES) / (mk / im))
# 논문 서술이 어느 값에서 나오는지: 36배는 학습 분할 정확값, 400배는 2.7M 반올림에서 418 -> "약 400"
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for k, v in res["variants"].items():
    print(k, f"영상 {v['images_ratio']:.2f}배, 마스크 {v['masks_ratio']:.1f}배, 영상당 {v['masks_per_image_ratio']:.2f}배 (OI 영상당 {v['masks_per_image']:.3f})")
