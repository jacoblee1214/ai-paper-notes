"""논문 표(표 1, 2, 4, XI)의 서술과 수치를 표준 라이브러리로 재계산한다. 결과: verify_results.json
논문 본문 서술 -> 표 수치에서 다시 계산한 값. 모델 실행 없음."""
import json
from pathlib import Path

OUT = Path(__file__).with_name("verify_results.json")

# 표 1 (COCO panoptic val2017): (방법, 백본, 에폭, PQ, PQTh, PQSt, APTh_pan, mIoU_pan, FLOPs G, fps)
T1 = [
    ("MaskFormer", "R50", 300, 46.5, 51.0, 39.8, 33.0, 57.8, 181, 17.6),
    ("Mask2Former", "R50", 50, 51.9, 57.7, 43.0, 41.7, 61.7, 226, 8.6),
    ("MaskFormer", "R101", 300, 47.6, 52.5, 40.3, 34.1, 59.3, 248, 14.0),
    ("Mask2Former", "R101", 50, 52.6, 58.5, 43.7, 42.6, 62.4, 293, 7.2),
    ("MaskFormer", "Swin-L", 300, 52.7, 58.5, 44.0, 40.1, 64.8, 792, 5.2),
    ("K-Net", "Swin-L", 36, 54.6, 60.2, 46.0, None, None, None, None),
    ("Mask2Former", "Swin-L", 100, 57.8, 64.2, 48.1, 48.6, 67.4, 868, 4.0),
]
N_THING, N_STUFF = 80, 53  # COCO panoptic 133 클래스 (논문 §4.1)


def main():
    res = {}

    # 1. PQ가 PQTh와 PQSt의 클래스 수 가중 평균인가 (PQ는 클래스별 PQ의 평균)
    rows = []
    for m, b, ep, pq, th, st, *_ in T1:
        calc = (N_THING * th + N_STUFF * st) / (N_THING + N_STUFF)
        rows.append({"method": m, "backbone": b, "PQ_paper": pq, "PQ_from_Th_St": round(calc, 2), "diff": round(calc - pq, 2)})
    res["t1_pq_consistency"] = rows
    res["t1_pq_max_abs_diff"] = max(abs(r["diff"]) for r in rows)

    # 2. 본문 서술: "MaskFormer를 5 PQ 넘게 앞선다" (백본별 차이)
    by = {(m, b): pq for m, b, _, pq, *_ in T1}
    res["t1_gain_over_maskformer"] = {b: round(by[("Mask2Former", b)] - by[("MaskFormer", b)], 1) for b in ("R50", "R101", "Swin-L")}
    res["t1_gain_over_knet_swinl"] = round(by[("Mask2Former", "Swin-L")] - by[("K-Net", "Swin-L")], 1)

    # 3. "6배 빨리 수렴": 에폭 대 반복 수. 표 XIa 각주: MaskFormer 원 구현은 배치 64로 300에폭, 배치 16이면 75에폭이 같은 반복 수.
    N = 1.0  # 학습 이미지 수를 1로 두면 반복 수 = 에폭 / 배치
    it = lambda ep, bs: ep * N / bs
    res["convergence_6x_claim"] = {
        "epochs_ratio_R50": 300 / 50,
        "iters_ratio_R50_if_maskformer_bs64": it(300, 64) / it(50, 16),
        "iters_ratio_R50_if_maskformer_bs16_75ep": it(75, 16) / it(50, 16),
        "iters_ratio_SwinL_if_maskformer_bs64": it(300, 64) / it(100, 16),
        "note": "6배는 에폭 수(데이터 통과 횟수) 비. 반복 수로는 R50에서 1.5배, Swin-L 행은 Mask2Former가 오히려 더 많이 돈다(MaskFormer Swin-L의 배치 크기는 표에 없어 64로 가정).",
    }

    # 4. FPS와 FLOPs (표 1)
    r50 = {m: (f, fps) for m, b, *_, f, fps in T1 if b == "R50"}
    res["t1_speed_R50"] = {"flops_ratio_M2F_over_MF": round(r50["Mask2Former"][0] / r50["MaskFormer"][0], 3),
                           "fps_ratio_M2F_over_MF": round(r50["Mask2Former"][1] / r50["MaskFormer"][1], 3)}

    # 5. 표 2 서술 확인
    res["t2_claims"] = {
        "swinL_AP_gain_over_HTC++": round(50.1 - 49.5, 1),
        "swinL_boundary_AP_gain_over_HTC++": round(36.2 - 34.1, 1),
        "R50_APS_gain_over_MaskFormer": round(23.4 - 16.4, 1),
        "R50_APL_gain_over_MaskFormer": round(64.8 - 54.2, 1),
        "swinL_APS_vs_HTC++": round(29.9 - 31.0, 1),
        "swinL_APS_vs_QueryInst": round(29.9 - 30.8, 1),
        "epochs_ratio_vs_MaskRCNN_LSJ": 400 / 50,
    }

    # 6. 표 4a-4b: 구성 요소를 하나씩 뺀 낙폭의 합과 셋을 한꺼번에 뺀 낙폭 (AP, PQ, mIoU)
    base = (43.7, 51.9, 47.2)
    drops = {
        "learnable_query": (42.9, 51.2, 45.4),
        "cross_first": (43.2, 51.6, 46.3),
        "no_dropout": (43.0, 51.3, 47.2),
    }
    all3 = (42.3, 50.8, 46.3)
    single = {k: tuple(round(b - x, 1) for b, x in zip(base, v)) for k, v in drops.items()}
    res["t4b_additivity"] = {
        "single_drops": single,
        "sum_of_single_drops": tuple(round(sum(d[i] for d in single.values()), 1) for i in range(3)),
        "joint_drop": tuple(round(b - x, 1) for b, x in zip(base, all3)),
        "note": "개별 낙폭의 합이 공동 낙폭보다 크다(특히 mIoU 2.7 대 0.9): 효과가 가산적이지 않음. 시드 반복이 없어 0.3-0.7 크기의 개별 낙폭은 잡음과 구분되지 않는다.",
    }

    # 7. 표 4c: 마스크 어텐션 대 가장 가까운 대안(마스크 풀링)의 차이
    res["t4c_masked_attention_vs_mask_pooling"] = {
        "AP": round(43.7 - 43.1, 1), "PQ": round(51.9 - 51.5, 1), "mIoU": round(47.2 - 46.0, 1),
        "vs_cross_attention": {"AP": round(43.7 - 37.8, 1), "PQ": round(51.9 - 47.1, 1), "mIoU": round(47.2 - 45.5, 1)},
    }

    # 8. 표 XIc, XId: 훈련 설정 개선과 디코더 개선의 분리 (MaskFormer -> Mask2Former)
    res["tXI_decomposition"] = {
        "maskformer_to_m2f_total_AP": round(43.7 - 34.0, 1),
        "from_training_params_AP": round(37.8 - 34.0, 1),
        "from_decoder_with_FPN_AP": round(41.5 - 37.8, 1),
        "from_msdeformattn_pixel_decoder_AP": round(43.7 - 41.5, 1),
        "total_PQ": round(51.9 - 46.5, 1), "training_params_PQ": round(48.2 - 46.5, 1),
        "decoder_FPN_PQ": round(50.7 - 48.2, 1), "pixel_decoder_PQ": round(51.9 - 50.7, 1),
    }

    # 9. 메모리: 18GB -> 6GB
    res["point_loss_memory_ratio"] = 18 / 6
    res["K_points"] = {"K": 112 * 112, "fraction_of_256x256_mask": 112 * 112 / (256 * 256)}

    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
