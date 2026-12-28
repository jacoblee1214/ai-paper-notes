"""R1: 표 1·2·4의 FLOPs 열을 모델 전체(백본 + MSDeformAttn 픽셀 디코더 + 트랜스포머 디코더 + 예측 헤드)의
곱셈-덧셈(MAC) 산술로 재현한다. 학습·추론 없음. 공식 설정(repo/configs, repo/mask2former/modeling)을 정적으로 읽고 옮긴 값이다.
결과: flops_full_model_results.json

세는 규칙(fvcore FlopCountAnalysis 관례 가정): 합성곱, 선형, 행렬곱(einsum/bmm)의 MAC만 센다.
MSDeformAttn의 표본 추출(CUDA 연산), 정규화, 활성화, 보간은 세지 않는다.
nn.MultiheadAttention의 Q·K^T는 가림이 있을 때 baddbmm이라 fvcore가 세지 않을 수 있으나 여기서는 두 경우를 모두 적는다.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("flops_full_model_results.json")
C = 256


def conv(h, w, cin, cout, k, groups=1):
    return h * w * cin * cout * k * k / groups


# ---------- 백본 ----------
def resnet_macs(h, w, blocks):
    """torchvision 방식(stride는 3x3, STRIDE_IN_1X1=False). 분류기 제외. 반환: 총 MAC, 단계별 채널."""
    total = conv(h // 2, w // 2, 3, 64, 7)
    h, w = h // 4, w // 4  # stem stride 2 + maxpool stride 2
    cin = 64
    for si, (planes, n) in enumerate(zip((64, 128, 256, 512), blocks)):
        cout = planes * 4
        for b in range(n):
            stride = 2 if (si > 0 and b == 0) else 1
            h2, w2 = h // stride, w // stride
            total += conv(h, w, cin, planes, 1)            # conv1 (stride는 3x3에 있음)
            total += conv(h2, w2, planes, planes, 3)       # conv2
            total += conv(h2, w2, planes, cout, 1)         # conv3
            if b == 0:
                total += conv(h2, w2, cin, cout, 1)        # downsample
            h, w, cin = h2, w2, cout
    return total, (256, 512, 1024, 2048)


def swin_macs(h, w, dim=192, depths=(2, 2, 18, 2), ws=12):
    n = (h // 4) * (w // 4)
    total = (h // 4) * (w // 4) * 3 * 16 * dim  # patch embed 4x4
    hh, ww, d = h // 4, w // 4, dim
    for si, depth in enumerate(depths):
        ph, pw = math.ceil(hh / ws) * ws, math.ceil(ww / ws) * ws  # 창 크기 배수로 패딩
        tok, tok_pad = hh * ww, ph * pw
        for _ in range(depth):
            total += tok * (3 * d * d + d * d + 8 * d * d)          # qkv, proj, MLP(4배)
            total += 2 * tok_pad * ws * ws * d                       # QK^T, AV (창 안)
        if si < len(depths) - 1:
            total += (hh // 2) * (ww // 2) * (4 * d) * (2 * d)       # patch merging
            hh, ww, d = hh // 2, ww // 2, d * 2
    return total, tuple(dim * 2 ** i for i in range(4))


# ---------- 픽셀 디코더 (MSDeformAttnPixelDecoder) ----------
def pixel_decoder_macs(h, w, chans, layers=6, ffn=1024, heads=8, levels=3, points=4, fpn_variant="msdeform"):
    out = {}
    h4, w4 = h // 4, w // 4
    sizes = [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)]
    # 입력 사영 1x1: res3, res4, res5 -> 256
    out["input_proj"] = sum(conv(a, b, cin, C, 1) for (a, b), cin in zip(sizes, chans[1:]))
    n = sum(a * b for a, b in sizes)
    per_layer = (n * C * C                        # value_proj
                 + n * C * (heads * levels * points * 2)  # sampling_offsets
                 + n * C * (heads * levels * points)      # attention_weights
                 + n * C * C                      # output_proj
                 + 2 * n * C * ffn)               # FFN
    out["deform_encoder"] = layers * per_layer
    out["lateral_1/4"] = conv(h4, w4, chans[0], C, 1)
    out["output_3x3_1/4"] = conv(h4, w4, C, C, 3)
    out["mask_features_1x1"] = conv(h4, w4, C, C, 1)
    return out


# ---------- 트랜스포머 디코더 (MultiScaleMaskedTransformerDecoder) ----------
def decoder_macs(h, w, Q, layers=9, ffn=2048, schedule=None, mask_heads=None, count_qk_with_mask=True,
                 num_classes=80):
    """schedule: 층마다 쓰는 해상도 분모. mask_heads: 마스크 예측 헤드 호출 횟수(기본 layers+1)."""
    sched = schedule or [32, 16, 8] * (layers // 3)
    out = {}
    cross = 0
    for s in sched:
        hw = (h // s) * (w // s)
        cross += 2 * hw * C * C                    # K, V 사영 (in_proj의 k, v 부분)
        cross += Q * C * C                         # Q 사영
        cross += Q * C * C                         # 출력 사영
        cross += Q * hw * C if count_qk_with_mask else 0  # QK^T
        cross += Q * hw * C                        # AV
    out["cross_attn"] = cross
    out["self_attn"] = layers * (4 * Q * C * C + 2 * Q * Q * C)
    out["ffn"] = layers * 2 * Q * C * ffn
    nh = (layers + 1) if mask_heads is None else mask_heads
    h4, w4 = h // 4, w // 4
    head = 3 * Q * C * C + Q * C * (num_classes + 1) + Q * C * h4 * w4  # mask_embed MLP(3), class, einsum
    out["pred_heads"] = nh * head
    return out


def total(d):
    return sum(d.values())


def full_model(h, w, backbone, Q, num_classes=80, **dec_kw):
    if backbone == "R50":
        bb, chans = resnet_macs(h, w, (3, 4, 6, 3))
    elif backbone == "R101":
        bb, chans = resnet_macs(h, w, (3, 4, 23, 3))
    else:
        bb, chans = swin_macs(h, w)
    pd = pixel_decoder_macs(h, w, chans)
    dc = decoder_macs(h, w, Q, num_classes=num_classes, **dec_kw)
    parts = {"backbone": bb, "pixel_decoder": total(pd), "transformer_decoder": total(dc)}
    return total(parts) / 1e9, {k: v / 1e9 for k, v in parts.items()}, pd, dc


def main():
    # COCO val 이미지: 짧은 변 800, 긴 변 최대 1333, 32의 배수로 패딩. 대표 크기 몇 개와 평균 면적 근사.
    sizes = {"800x1088(640x480 계열)": (800, 1088), "800x1216(4:3보다 긴 영상)": (800, 1216),
             "fitted_area_889746": (800, 1120)}  # 기존 적합 면적(8.9e5)에 가장 가까운 32 배수 크기
    paper = {"R50": 226, "R101": 293, "Swin-L": 868}
    Qs = {"R50": 100, "R101": 100, "Swin-L": 200}
    res = {"rules": "MAC, fvcore 관례: 합성곱·선형·행렬곱만. MSDeformAttn 표본 추출·정규화·활성화·보간 제외."}
    res["full_model_G"] = {}
    for sname, (h, w) in sizes.items():
        res["full_model_G"][sname] = {}
        for bb in ("R50", "R101", "Swin-L"):
            g, parts, pd, dc = full_model(h, w, bb, Qs[bb])
            res["full_model_G"][sname][bb] = {"total": round(g, 1), "paper": paper[bb],
                                              "ratio_to_paper": round(g / paper[bb], 3),
                                              "parts": {k: round(v, 1) for k, v in parts.items()}}
    h, w = sizes["800x1088(640x480 계열)"]

    # 면적 하나를 풀어 쓴 적합: R50 총합이 226G가 되는 면적 (닫힌 식 이분법)
    def r50_total(area):
        hh = int(math.sqrt(area * 0.75) // 32 * 32)
        ww = int(area / hh // 32 * 32)
        return full_model(hh, ww, "R50", 100)[0], hh, ww

    lo, hi = 3e5, 2e6
    for _ in range(40):
        mid = (lo + hi) / 2
        if r50_total(mid)[0] < 226:
            lo = mid
        else:
            hi = mid
    res["area_solving_R50_226G"] = {"area_px": round(mid), "equiv_size": r50_total(mid)[1:], "note": "R50 총합이 226G가 되는 입력 면적. 표 4d 네 차이로 적합한 면적(889,746)과 비교한다."}

    # 표 4a, 4c, 4d (R50, Q=100) 을 위 입력 크기(800x1120)에서
    h, w = 800, 1120
    base = full_model(h, w, "R50", 100)[0]
    rows = {}
    rows["4a/4c/4d_full(masked, efficient m.s.)"] = (base, 226)
    # 마스크 어텐션 없음: 마스크 헤드는 마지막 한 번만, QK^T는 마스크 없이 bmm이라 센다
    rows["4a_cross_attention(no mask)"] = (full_model(h, w, "R50", 100, mask_heads=1)[0], 213)
    for name, sched, paperv in [("4d_single_1/32", [32] * 9, 218), ("4d_single_1/16", [16] * 9, 222),
                                ("4d_single_1/8", [8] * 9, 239)]:
        rows[name] = (full_model(h, w, "R50", 100, schedule=sched)[0], paperv)
    # naive m.s.: 층마다 세 해상도를 이어 붙임 -> K/V 사영과 어텐션이 세 해상도 합
    def naive():
        _, _, pd, dc = full_model(h, w, "R50", 100)
        hw = sum((h // s) * (w // s) for s in (32, 16, 8))
        cross = 9 * (2 * hw * C * C + 2 * 100 * hw * C + 2 * 100 * C * C)
        d = dict(dc)
        d["cross_attn"] = cross
        bb = resnet_macs(h, w, (3, 4, 6, 3))[0]
        return (bb + total(pd) + total(d)) / 1e9
    rows["4d_naive_ms"] = (naive(), 247)
    res["table4_R50_at_800x1120_G"] = {k: {"model": round(a, 1), "paper": b, "diff": round(a - b, 1), "rel": round((a - b) / b, 3)}
                                       for k, (a, b) in rows.items()}
    # 차이만 비교 (절대 수준 오프셋 제거)
    ref_m, ref_p = rows["4d_single_1/32"][0], 218
    res["table4d_differences_vs_single_1/32"] = {k: {"model": round(rows[k][0] - ref_m, 1), "paper": rows[k][1] - ref_p}
                                                 for k in ("4d_single_1/16", "4d_single_1/8", "4d_naive_ms", "4a/4c/4d_full(masked, efficient m.s.)")}
    res["table4a_masked_minus_cross_attn"] = {"model": round(rows["4a/4c/4d_full(masked, efficient m.s.)"][0] - rows["4a_cross_attention(no mask)"][0], 1), "paper": 226 - 213}

    # 부분: R50 총합의 구성 (800x1120)
    g, parts, pd, dc = full_model(h, w, "R50", 100)
    res["R50_breakdown_G"] = {"backbone_R50": round(parts["backbone"], 1), "pixel_decoder": {k: round(v / 1e9, 2) for k, v in pd.items()},
                              "transformer_decoder": {k: round(v / 1e9, 2) for k, v in dc.items()}}
    # 차이 R101-R50, SwinL 와 질의 수 효과
    res["R101_minus_R50"] = {"model": round(full_model(h, w, "R101", 100)[0] - g, 1), "paper": 293 - 226}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
