"""블록 하나가 역전파를 위해 보관하는 텐서(원소 수)를 작은 모듈에서 세어 n*d 항과 h*n^2 항으로 적합하고,
논문 표 1a의 "디코더 블록 하나당 GPU 메모리 증가"(배치 16)와 비교한다. 학습하지 않는다(기울기 계산 없음, 보관량만 센다).

실행: python saved_tensor_measure.py   (CPU, 수 초). 결과는 이 파일 옆 saved_tensor_measure_results.json.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import minimal_impl as M

OUT = Path(__file__).parent / "saved_tensor_measure_results.json"


def saved_elems(n, d, h, B=1):
    torch.manual_seed(0)
    blk = M.Block(d, h)
    pstore = {p.untyped_storage().data_ptr() for p in blk.parameters()}
    seen = {}

    def pack(t):
        st = t.untyped_storage()
        if st.data_ptr() not in pstore:
            seen[st.data_ptr()] = st.nbytes() // t.element_size()
        return t

    x = torch.randn(B, n, d, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = blk(x)
    return sum(seen.values())


rows = []
for n in (16, 32, 64, 96):
    for d, h in ((32, 2), (64, 4), (128, 4)):
        rows.append((n, d, h, saved_elems(n, d, h)))
A = np.array([[n * d, h * n * n] for n, d, h, _ in rows], dtype=float)
y = np.array([e for *_, e in rows], dtype=float)
(a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
resid = float(np.abs(A @ np.array([a, b]) - y).max() / y.max())

res = {"fit_a_per_nd": float(a), "fit_b_per_hn2": float(b), "max_rel_resid": resid,
       "points": [{"n": n, "d": d, "h": h, "elems": e} for n, d, h, e in rows]}

# 논문 표 1a: 디코더 깊이 1,2,4,8 -> GPU 메모리 7.9, 10.2, 14.7, 23.7 GB (배치 16)
depths = np.array([1, 2, 4, 8.0])
mem = np.array([7.9, 10.2, 14.7, 23.7])
slope, icpt = np.polyfit(depths, mem, 1)
res["table1a_linear_fit"] = {"slope_GB_per_decoder_block": float(slope), "intercept_GB": float(icpt),
                             "max_abs_resid_GB": float(np.abs(slope * depths + icpt - mem).max())}

# 디코더 블록(n=1568, d=384, h=6)과 인코더 블록(n=160, d=768, h=12)의 보관 원소 수 (표본 하나)
dec = a * 1568 * 384 + b * 6 * 1568**2
enc = a * 160 * 768 + b * 12 * 160**2
B = 16
res["predicted"] = {
    "decoder_block_elems_per_sample": float(dec),
    "encoder_block_elems_per_sample": float(enc),
    "decoder_over_encoder_block": float(dec / enc),
    "decoder_block_GB_batch16_fp16": float(dec * B * 2 / 1e9),
    "decoder_block_GB_batch16_fp32": float(dec * B * 4 / 1e9),
    "attention_matrix_share_of_decoder_block": float(b * 6 * 1568**2 / dec),
    "paper_slope_GB_per_decoder_block": float(slope),
}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
