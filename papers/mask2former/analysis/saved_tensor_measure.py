"""R2: 마스크 손실 대 점 손실이 역전파용으로 보관하는 텐서의 바이트를 CPU에서 실측한다(작은 크기, 가중치 갱신 없음).

공식 criterion.py(loss_masks)의 연산 순서를 같은 순서로 옮겼다: 매칭된 예측 마스크 인덱싱, 정답 마스크 정렬,
점 좌표(균일 + 불확실도 상위), grid_sample, sigmoid CE, dice. 마스크 손실 변형은 MaskFormer 방식(예측을 정답 해상도로 확대한 뒤
전 화소에서 같은 두 손실)이다. torch.jit.script는 쓰지 않는다(저장 텐서를 autograd hook으로 보려고. jit 융합은 보관량을 더 줄일 수 있어 한계로 적는다).
torch.autograd.graph.saved_tensors_hooks로 역전파가 붙잡은 텐서를 모으고, 같은 저장소(storage)는 한 번만 센다.
결과: saved_tensor_measure_results.json
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).with_name("saved_tensor_measure_results.json")
torch.manual_seed(0)


def dice_loss(inputs, targets, num_masks):
    inputs = inputs.sigmoid().flatten(1)
    num = 2 * (inputs * targets).sum(-1)
    den = inputs.sum(-1) + targets.sum(-1)
    return (1 - (num + 1) / (den + 1)).sum() / num_masks


def sigmoid_ce_loss(inputs, targets, num_masks):
    return F.binary_cross_entropy_with_logits(inputs, targets, reduction="none").mean(1).sum() / num_masks


def point_sample(inp, coords):  # inp (N,1,H,W), coords (N,K,2) in [0,1]
    return F.grid_sample(inp, coords[:, :, None, :] * 2 - 1, align_corners=False)[:, :, :, 0]


def uncertain_coords(logits, K, oversample=3.0, importance=0.75):
    N = logits.shape[0]
    cand = torch.rand(N, int(K * oversample), 2)
    unc = -point_sample(logits, cand)[:, 0].abs()
    n_unc = int(importance * K)
    idx = unc.topk(n_unc, dim=1).indices
    chosen = torch.gather(cand, 1, idx[..., None].expand(-1, -1, 2))
    return torch.cat([chosen, torch.rand(N, K - n_unc, 2)], dim=1)


class Tracker:
    def __init__(self):
        self.storages = {}

    def pack(self, t):
        st = t.untyped_storage()
        self.storages[st.data_ptr()] = st.nbytes()
        return t

    @staticmethod
    def unpack(t):
        return t

    def total(self):
        return sum(self.storages.values())


def make_inputs(B, Q, h, w, H, W, M_per_img, layers):
    """h x w: 예측 해상도(1/4), H x W: 정답 해상도. 층마다 독립 로짓(기울기 필요)."""
    preds = [torch.randn(B, Q, h, w, requires_grad=True) for _ in range(layers)]
    tgts = [(torch.rand(M_per_img, H, W) > 0.5).float() for _ in range(B)]
    indices = [(torch.randperm(Q)[:M_per_img], torch.arange(M_per_img)) for _ in range(B)]
    return preds, tgts, indices


def loss_point(pred, tgts, indices, K, num_masks):
    bi = torch.cat([torch.full_like(s, i) for i, (s, _) in enumerate(indices)])
    si = torch.cat([s for s, _ in indices])
    src = pred[bi, si][:, None]                                  # 매칭된 마스크 인덱싱 (복사본)
    tgt = torch.cat([t[j] for t, (_, j) in zip(tgts, indices)])[:, None]
    with torch.no_grad():
        coords = uncertain_coords(src, K)
        labels = point_sample(tgt, coords)[:, 0]
    logits = point_sample(src, coords)[:, 0]
    return sigmoid_ce_loss(logits, labels, num_masks) + dice_loss(logits, labels, num_masks)


def loss_mask(pred, tgts, indices, num_masks, H, W):
    bi = torch.cat([torch.full_like(s, i) for i, (s, _) in enumerate(indices)])
    si = torch.cat([s for s, _ in indices])
    src = pred[bi, si][:, None]
    src = F.interpolate(src, size=(H, W), mode="bilinear", align_corners=False)[:, 0].flatten(1)
    tgt = torch.cat([t[j] for t, (_, j) in zip(tgts, indices)]).flatten(1)
    return sigmoid_ce_loss(src, tgt, num_masks) + dice_loss(src, tgt, num_masks)


def run(kind, B, Q, h, w, H, W, M_per_img, layers, K):
    preds, tgts, indices = make_inputs(B, Q, h, w, H, W, M_per_img, layers)
    M = B * M_per_img
    tr = Tracker()
    with torch.autograd.graph.saved_tensors_hooks(tr.pack, tr.unpack):
        total = 0
        for p in preds:
            total = total + (loss_point(p, tgts, indices, K, M) if kind == "point"
                             else loss_mask(p, tgts, indices, M, H, W))
    total.backward()  # 기울기 값 한 번(가중치 갱신 없음)
    unit = M * H * W * 4 * layers  # 정답 해상도 텐서 1개 x 매칭 마스크 x 층 (fp32)
    return {"saved_bytes": tr.total(), "saved_MB": round(tr.total() / 1e6, 2),
            "tensor_equivalents_per_mask_per_layer_at_gt_res": round(tr.total() / unit, 3),
            "n_unique_storages": len(tr.storages)}


def main():
    res = {"note": "fp32, CPU, jit 없음. 보관량은 손실 계산이 붙잡은 서로 다른 저장소 바이트 합(모델 본체의 보관량은 제외).",
           "runs": {}}
    cfg = dict(B=2, Q=100, h=64, w=64, M_per_img=8, layers=10)
    for H in (128, 256, 512):
        K = round(12544 / 1024 ** 2 * H * H * 1.0)  # 정답 해상도 대비 점 비율(1.2%)을 유지
        K = max(K, 64)
        r_mask = run("mask", H=H, W=H, K=K, **cfg)
        r_pt = run("point", H=H, W=H, K=K, **cfg)
        res["runs"][f"gt{H}x{H}_pred64x64_K{K}"] = {
            "mask_loss": r_mask, "point_loss": r_pt,
            "ratio_mask_over_point": round(r_mask["saved_bytes"] / r_pt["saved_bytes"], 2)}
    # 외삽: 정답 1024x1024, 층 10, 텐서 등가수 T로 12 GB 절감에 필요한 매칭 마스크 수
    big = res["runs"]["gt512x512_pred64x64_K" + str(max(round(12544 / 1024 ** 2 * 512 * 512), 64))]
    T = big["mask_loss"]["tensor_equivalents_per_mask_per_layer_at_gt_res"]
    res["extrapolation_to_1024"] = {
        "T_mask_loss_tensor_equivalents": T,
        "masks_needed_for_12GB_saving": round(12e9 / (1024 * 1024 * 4 * 10 * T), 1),
        "saved_GB_at_1024_by_matched_masks_M": {str(m): round(m * 1024 * 1024 * 4 * 10 * T / 1e9, 2) for m in (7, 15, 30, 100)},
        "note": "T는 정답 해상도 텐서(fp32) 몇 개분을 마스크당 층당 보관하는가. 필요 마스크 수는 GPU 한 장의 매칭 마스크 합이다. 점 손실의 잔여 보관(예측 해상도 복사본)은 무시한 근사."}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
