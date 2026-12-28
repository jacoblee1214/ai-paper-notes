"""무작위 초기화 상태에서 DETR 매칭 비용 성분의 크기와 분류 손실 정규화 두 방식의 배율을 잰다(학습 없음, 배치 하나).
결과: loss_diagnostics_results.json (이 파일 위치 기준)."""
import json
from pathlib import Path

import torch

from minimal_impl import cost_components, set_loss

OUT = Path(__file__).parent / "loss_diagnostics_results.json"
K, N, M = 91, 100, 7  # COCO 91 클래스 인덱스, 질의 100, 영상당 평균 객체 7(논문 4절)


def rand_boxes(n, g):
    return torch.cat([torch.rand(n, 2, generator=g) * 0.6 + 0.2, torch.rand(n, 2, generator=g) * 0.3 + 0.1], 1)


def main():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(1, N, K + 1, generator=g)
    boxes = rand_boxes(N, g)[None]
    t = {"labels": torch.randint(0, K, (M,), generator=g), "boxes": rand_boxes(M, g)}
    comps = cost_components(logits[0], boxes[0], t["labels"], t["boxes"])
    w = (1.0, 5.0, 2.0)
    res = {"setting": {"N": N, "M": M, "K": K, "weights": w, "note": "무작위 초기화 상태의 로짓·박스 한 배치"}}
    var = [(wi * c.std()).item() ** 2 for wi, c in zip(w, comps)]
    res["cost_components"] = {n: {"mean_abs": c.abs().mean().item(), "std": c.std().item(),
                                  "weighted_std": wi * c.std().item(), "weighted_var_share": v / sum(var)}
                              for n, c, wi, v in zip(("class", "l1", "giou"), comps, w, var)}
    out = {"pred_logits": logits, "pred_boxes": boxes, "aux_outputs": []}
    a = set_loss(out, [t], K, ce_norm="weighted_mean")["layer0"]["loss_ce"].item()
    b = set_loss(out, [t], K, ce_norm="num_boxes")["layer0"]["loss_ce"].item()
    sw = M + (N - M) * 0.1
    res["ce_normalization"] = {"sum_weights": sw, "num_boxes": M, "denominator_ratio": sw / M,
                               "loss_ce_weighted_mean": a, "loss_ce_num_boxes": b, "ratio_num_boxes_over_weighted": b / a}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
