"""DETR 표 1·2의 파라미터 수와 GFLOPs(실제로는 G-MAC)를 닫힌 식으로 다시 계산한다. 학습·모델 실행 없음.
결과: arith_results.json (이 파일 위치 기준으로 저장)."""
import json
from pathlib import Path

from minimal_impl import (decoder_layer_params, detr_nonbackbone_params, encoder_layer_params, ffn_params,
                          resnet_stats, transformer_macs)

OUT = Path(__file__).parent / "arith_results.json"
R50, R101 = (3, 4, 6, 3), (3, 4, 23, 3)


def detr_macs(H, W, blocks=R50, dc5=False, enc=6, dec=6):
    s = resnet_stats(H, W, blocks, dc5)
    h, w = s["feat_hw"]
    t = transformer_macs(h * w, enc=enc, dec=dec)
    S = h * w
    return {"backbone": s["macs"], **t, "encoder_attn_scores": enc * 2 * 256 * S * S,  # encoder 항목의 부분집합(합계에 넣지 않음)
            "total": s["macs"] + sum(t.values()), "tokens": S}


def detr_params(blocks=R50, enc=6, dec=6, f=2048, frozen_bn=True, trainable_only=False):
    """백본 합성곱 + 나머지. frozen_bn: 동결 BN은 버퍼라 제외. trainable_only: conv1·layer1(얼림)도 제외(main.py의
    'number of params'는 requires_grad인 것만 센다)."""
    s = resnet_stats(224, 224, blocks)
    bb = s["conv_params"] + (0 if frozen_bn else s["bn_params"])
    if trainable_only:
        bb -= s["frozen_stem_layer1_params"]
    return bb, detr_nonbackbone_params(enc=enc, dec=dec, f=f)


def main():
    res = {}
    # 표 1: 모수 하나(짧은 변 800의 4:3 영상)로 계산한 G-MAC. 논문은 검증 영상 100장 평균(부록 A.3).
    t1 = {"DETR": (R50, False, 86, 41), "DETR-DC5": (R50, True, 187, 41), "DETR-R101": (R101, False, 152, 60),
          "DETR-DC5-R101": (R101, True, 253, 60)}
    rows = {}
    for name, (blk, dc5, gf, pm) in t1.items():
        m = detr_macs(800, 1066, blk, dc5)
        bb, nb = detr_params(blk)
        rows[name] = {"paper_gflops": gf, "recomputed_gmac_800x1066": m["total"] / 1e9,
                      "ratio": m["total"] / 1e9 / gf, "paper_params_M": pm,
                      "recomputed_params_M_frozenBN": (bb + nb) / 1e6,
                      "recomputed_params_trainable": sum(detr_params(blk, trainable_only=True)),
                      "tokens": m["tokens"],
                      "backbone_gmac": m["backbone"] / 1e9, "encoder_gmac": m["encoder"] / 1e9,
                      "encoder_attn_scores_gmac": m["encoder_attn_scores"] / 1e9,
                      "decoder_gmac": m["decoder"] / 1e9}
    res["table1"] = rows
    # 영상 크기 모수 하나를 DETR(R50) 한 행에 맞추면 나머지 세 행이 따라오는가
    lo, hi = 0.8, 1.6
    for _ in range(40):
        k = (lo + hi) / 2
        g = detr_macs(round(800 * k), round(1066 * k))["total"] / 1e9
        lo, hi = (k, hi) if g < 86 else (lo, k)
    fit = {"scale_k": k, "size": [round(800 * k), round(1066 * k)]}
    for name, (blk, dc5, gf, _) in t1.items():
        g = detr_macs(*fit["size"], blk, dc5)["total"] / 1e9
        fit[name] = {"paper": gf, "pred": g, "ratio": g / gf}
    res["table1_fit_one_size_param"] = fit
    res["table2_at_fit_size"] = {L: {"paper": gf, "pred": detr_macs(*fit["size"], enc=L)["total"] / 1e9}
                                 for L, (gf, _) in {0: (76, 0), 3: (81, 0), 6: (86, 0), 12: (95, 0)}.items()}
    # 표 2: 인코더 층 수
    t2 = {0: (76, 33.4), 3: (81, 37.4), 6: (86, 41.3), 12: (95, 49.2)}
    rows2 = {}
    for L, (gf, pm) in t2.items():
        m = detr_macs(800, 1066, enc=L)
        bb, nb = detr_params(enc=L)
        rows2[L] = {"paper_gflops": gf, "recomputed": m["total"] / 1e9, "paper_params_M": pm,
                    "recomputed_params_M": (bb + nb) / 1e6,
                    "recomputed_params_trainable_M": sum(detr_params(enc=L, trainable_only=True)) / 1e6}
    res["table2"] = rows2
    d, f = 256, 2048
    res["per_layer"] = {"encoder_layer_params": encoder_layer_params(d, f), "decoder_layer_params": decoder_layer_params(d, f),
                        "ffn_params": ffn_params(d, f),
                        "paper_table2_per6enc_M": 41.3 - 33.4, "recomputed_per6enc_M": 6 * encoder_layer_params(d, f) / 1e6}
    # 서술: 41.3M 중 ResNet-50 23.5M, Transformer 17.8M. FFN 제거 시 28.7M, "Transformer에 10.8M만 남음"
    bb, nb = detr_params()
    bb_bn = bb + resnet_stats(224, 224)["bn_params"]
    ffn_total = 12 * ffn_params(d, f)
    res["text_claims"] = {
        "resnet50_params_M_incl_bn": bb_bn / 1e6, "resnet50_params_M_frozen_bn_as_buffer": bb / 1e6,
        "nonbackbone_params_M": nb / 1e6, "paper_nonbackbone_M": 17.8,
        "total_recomputed_M": (bb + nb) / 1e6, "paper_total_M": 41.3,
        "gap_M": (bb + nb) / 1e6 - 41.3,
        "frozen_stem_layer1_params": resnet_stats(224, 224)["frozen_stem_layer1_params"],
        "trainable_total": sum(detr_params(trainable_only=True)),
        "trainable_total_M": sum(detr_params(trainable_only=True)) / 1e6,
        "ffn_total_M": ffn_total / 1e6, "paper_ffn_removal_M": 41.3 - 28.7,
        "total_without_ffn_M": (bb + nb - ffn_total) / 1e6, "paper_without_ffn_M": 28.7,
        "nonbackbone_without_ffn_M": (nb - ffn_total) / 1e6, "paper_transformer_left_M": 10.8,
    }
    # 어텐션 비용: 인코더 자기 어텐션 점수 대 전체, DC5에서 16배
    a = detr_macs(800, 1066)
    b = detr_macs(800, 1066, dc5=True)
    res["dc5_attention_ratio"] = {"tokens": [a["tokens"], b["tokens"]],
                                  "scores_ratio": b["encoder_attn_scores"] / a["encoder_attn_scores"],
                                  "paper_says": 16}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
