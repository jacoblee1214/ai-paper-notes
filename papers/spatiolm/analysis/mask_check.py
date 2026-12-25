"""공식 코드의 frame attention 마스크 호출을 정적으로 대조한다(torch 없이 numpy로 같은 함수를 옮겨 계산).

대상(커밋 9cdbee0): repo/src/spatiolm/models/utils.py::make_vision_attn_mask(seq_len, frm_len, ...)  (frm_len = "단일 프레임의 토큰 수")
호출: repo/src/spatiolm/models/modules/qwen{2,3}.py::prepare_pos_attn_mask(frame_nums, cond_embeds)
      -> make_vision_attn_mask(token_num, frame_nums, attn_type="frame")  # 두 번째 인자에 '프레임 수'를 넘김
frame_num 의 출처: repo/src/spatiolm/models/internvl/modeling_internvl3r_chat.py  frame_num = vit_batch_size // B (샘플당 타일·프레임 수)

실행: python3 -I analysis/mask_check.py -> analysis/mask_check_results.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "mask_check_results.json"


def block_diag_mask(seq_len, frm_len):
    """repo의 make_vision_attn_mask(attn_type='frame')와 같은 규칙: 크기 frm_len 정사각 블록의 대각 배치."""
    assert seq_len % frm_len == 0
    m = np.zeros((seq_len, seq_len), dtype=bool)
    for b in range(seq_len // frm_len):
        m[b * frm_len:(b + 1) * frm_len, b * frm_len:(b + 1) * frm_len] = True
    return m


res = {}
# 작은 예: 프레임 3개, 프레임당 토큰 4개
F, T = 3, 4
seq = F * T
intended = block_diag_mask(seq, T)   # 프레임별 블록 (논문 서술)
called = block_diag_mask(seq, F)     # 코드 호출과 같음: frm_len = 프레임 수
res["toy"] = {"frames": F, "tokens_per_frame": T, "seq": seq, "block_size_intended": T, "block_size_called": F,
              "same_mask": bool((intended == called).all()), "pairs_intended": int(intended.sum()), "pairs_called": int(called.sum()),
              "same_frame_pairs_missing": int((intended & ~called).sum()), "cross_frame_pairs_added": int((called & ~intended).sum())}
# 실제 규모: 448 입력, 타일당 256 토큰(pixel shuffle 0.5), 타일 수 1..12(+썸네일)
rows = []
for f in (2, 5, 13, 48):
    t = 256
    s = f * t
    rows.append({"frames": f, "tokens_per_frame": t, "seq": s, "intended_block": t, "called_block": f,
                 "attended_fraction_intended": round(t / s, 4), "attended_fraction_called": round(f / s, 4)})
res["realistic"] = rows
# frame_num 이 프레임당 토큰 수와 같을 때만 두 마스크가 같다
res["equal_only_if"] = "frames == tokens_per_frame (예: 256프레임 x 256토큰), 실제 설정(12~48프레임)에서는 해당 없음"
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res["toy"]))
