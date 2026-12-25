"""해상도별 토큰 수, 영상 토큰 한도, 시간 번호 간격, 파라미터 수 산술 (표준 라이브러리만, 수 초). 공식 코드는 실행하지 않는다.

- smart_resize: transformers v4.49.0 `image_processing_qwen2_vl.py`와 같은 규칙(28 배수 반올림, 상한은 floor, 하한은 ceil).
- 영상 시간 번호: v4.49.0 `modeling_qwen2_5_vl.py` get_rope_index의 식
  t_index = long(arange(grid_t) * second_per_grid_t * tokens_per_second) 를 그대로 다시 쓴 것.
- 파라미터: Hub config.json(3B/7B/72B, 아래 CONFIGS에 옮겨 둠)과 Hub 안전텐서 합계(HF API, 2026-12-25)와 비교한다.

실행: python3 analysis/token_arith.py   (결과: analysis/token_results.json)
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "token_results.json"
R = {}

# Hub config.json에서 옮긴 값 (Qwen/Qwen2.5-VL-{3B,7B,72B}-Instruct, 2026-12-25). 가중치는 받지 않았다.
CONFIGS = {
 "3B": {
  "hidden_size": 2048,
  "intermediate_size": 11008,
  "num_hidden_layers": 36,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "vocab_size": 151936,
  "tie_word_embeddings": True,
  "vision_config": {
   "depth": 32,
   "hidden_size": 1280,
   "intermediate_size": 3420,
   "num_heads": 16,
   "out_hidden_size": 2048,
   "patch_size": 14
  }
 },
 "7B": {
  "hidden_size": 3584,
  "intermediate_size": 18944,
  "num_hidden_layers": 28,
  "num_attention_heads": 28,
  "num_key_value_heads": 4,
  "vocab_size": 152064,
  "tie_word_embeddings": False,
  "vision_config": {
   "depth": 32,
   "hidden_size": 1280,
   "intermediate_size": 3420,
   "num_heads": 16,
   "out_hidden_size": 3584,
   "patch_size": 14
  }
 },
 "72B": {
  "hidden_size": 8192,
  "intermediate_size": 29568,
  "num_hidden_layers": 80,
  "num_attention_heads": 64,
  "num_key_value_heads": 8,
  "vocab_size": 152064,
  "tie_word_embeddings": False,
  "vision_config": {
   "depth": 32,
   "hidden_size": 1280,
   "intermediate_size": 3456,
   "num_heads": 16,
   "out_hidden_size": 8192,
   "patch_size": 14
  }
 }
}


def smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = math.floor(h / beta / factor) * factor
        wb = math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


CODE = dict(min_pixels=56 * 56, max_pixels=28 * 28 * 1280)      # transformers 코드 기본 (1280토큰)
HUB = dict(min_pixels=3136, max_pixels=12845056)                  # Hub preprocessor_config.json (16384토큰)
assert HUB["max_pixels"] == 16384 * 28 * 28


def toks(h, w, cfg):
    hb, wb = smart_resize(h, w, **cfg)
    n = (hb // 28) * (wb // 28)
    return {"resized": [hb, wb], "llm_tokens": n, "vit_patches": 4 * n}


# ---- 1. 해상도별 토큰 수 -------------------------------------------------
SIZES = {
    "224x224": (224, 224), "336x336": (336, 336), "448x448": (448, 448), "640x480 (VGA)": (480, 640),
    "1280x720": (720, 1280), "1920x1080": (1080, 1920), "2560x1440": (1440, 2560), "3840x2160 (4K)": (2160, 3840),
    "4032x3024 (폰 사진)": (3024, 4032), "A4 300dpi 2480x3508": (3508, 2480), "A4 600dpi 4960x7016": (7016, 4960),
    "ScreenSpot-Pro형 5120x2880": (2880, 5120), "1344x1344": (1344, 1344), "20x2000 (긴 띠)": (20, 2000),
}
R["image_tokens"] = {}
for name, (h, w) in SIZES.items():
    R["image_tokens"][name] = {"hub_default(max 16384토큰)": toks(h, w, HUB), "code_default(max 1280토큰)": toks(h, w, CODE)}
# 224x224 -> 8x8 = 64 (+ vision_start/end 2 = 66), Qwen2-VL과 같은 값
assert R["image_tokens"]["224x224"]["hub_default(max 16384토큰)"]["llm_tokens"] == 64
# 논문 본문 "높이·너비는 28의 배수로 맞춘다"에는 하한/상한 설명이 없다. 아래가 코드 규칙.
# 하한: 3136 px (= 56x56) 이하이면 확대된다.
R["min_pixel_example"] = {"20x20": toks(20, 20, HUB), "100x100": toks(100, 100, HUB)}

# 해상도 하나가 28 배수로 반올림되는 비율: 28의 배수가 아니면 최대 14 px 변형
R["resize_distortion_1080p"] = {
    "orig": [1080, 1920], "resized": list(smart_resize(1080, 1920, **HUB)),
    "aspect_orig": 1920 / 1080, "aspect_resized": smart_resize(1080, 1920, **HUB)[1] / smart_resize(1080, 1920, **HUB)[0],
}

# ---- 2. 영상 토큰 한도 (논문 §3.3.4: 프레임 <= 768, 영상 토큰 <= 24,576) --------------
FRAME_CAP, TOKEN_CAP = 768, 24576
R["video_cap"] = {
    "frame_cap": FRAME_CAP, "token_cap": TOKEN_CAP, "grids_at_cap": FRAME_CAP // 2,
    "tokens_per_grid_if_both_bind": TOKEN_CAP / (FRAME_CAP // 2),
    "px_per_frame_if_both_bind": TOKEN_CAP / (FRAME_CAP // 2) * 28 * 28,
    "side_px_if_square": math.sqrt(TOKEN_CAP / (FRAME_CAP // 2) * 28 * 28),
    "note": "프레임 2개가 한 격자(temporal_patch_size=2). 격자당 토큰 = (H/28)*(W/28). 프레임 768개면 격자 384개, 64토큰/격자 = 224x224 한 장 분량",
}
R["video_budget"] = []
for label, secs in [("10 s", 10), ("1 min", 60), ("5 min", 300), ("10 min", 600), ("30 min", 1800), ("1 h", 3600), ("3 h", 10800)]:
    frames_at_2fps = secs * 2
    frames = min(frames_at_2fps, FRAME_CAP)
    grids = frames // 2
    eff_fps = frames / secs
    tok_per_grid_max = TOKEN_CAP / grids
    # 토큰 한도가 걸리면 격자당 토큰, 정사각 프레임 한 변 (28 배수 내림)
    side = math.floor(math.sqrt(tok_per_grid_max) * 28 / 28) * 28
    R["video_budget"].append({
        "duration": label, "seconds": secs, "frames_at_2fps": frames_at_2fps, "frames_used": frames, "effective_fps": round(eff_fps, 4),
        "grids": grids, "sec_per_grid": round(secs / grids, 3), "tokens_per_grid_allowed": round(tok_per_grid_max, 1),
        "square_side_px_allowed": side, "frame_cap_binds": frames_at_2fps > FRAME_CAP,
    })
# 프레임 상한이 처음 걸리는 길이: 768 / 2 fps = 384 s
R["frame_cap_binds_after_seconds"] = FRAME_CAP / 2.0
# 한 프레임 해상도를 고정했을 때 토큰 한도가 걸리는 프레임 수
R["token_cap_frames_at_res"] = {
    name: {"tokens_per_grid": g, "max_grids": TOKEN_CAP // g, "max_frames": 2 * (TOKEN_CAP // g), "seconds_at_2fps": (TOKEN_CAP // g)}
    for name, g in [("224x224", 64), ("448x448", 256), ("672x672", 576), ("1280x720 (28배수 1288x728 근사 -> 46x26)", 46 * 26)]
}

# ---- 3. 절대 시간 MRoPE: 시간 번호 간격 ----------------------------------------
TPS = 2  # vision_config.tokens_per_second (3B/7B/72B config.json 모두 2)


def time_ids(grid_t, fps, tps=TPS):
    sec_per_grid = 2 / fps  # temporal_patch_size / fps (qwen-vl-utils가 second_per_grid_ts로 넘김)
    return [int(i * sec_per_grid * tps) for i in range(grid_t)]  # torch .long()은 0 방향 절단(양수라 내림)


R["time_ids"] = []
for fps in [0.25, 0.5, 1, 2, 4, 8, 16]:
    ids = time_ids(40, fps)
    diffs = sorted(set(b - a for a, b in zip(ids, ids[1:])))
    dup = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    R["time_ids"].append({"fps": fps, "sec_per_grid": 2 / fps, "ideal_step": 2 / fps * TPS, "first_ids": ids[:8],
                          "distinct_steps": diffs, "duplicate_adjacent_pairs_in_40": dup})
# 1시간 영상을 768프레임으로: fps_eff = 768/3600
fe = 768 / 3600
ids = time_ids(384, fe)
R["one_hour_768frames"] = {"fps_eff": fe, "ideal_step": 2 / fe * TPS, "steps": sorted(set(b - a for a, b in zip(ids, ids[1:]))), "max_id": ids[-1],
                           "ids_per_video_token_ratio": ids[-1] / (384 * 64)}
# 시간 번호 해상도: 1/TPS 초 = 0.5초. 영상 뒤 텍스트 시작 위치 = max(t, h, w) + 1
R["text_start_after_video"] = {}
for label, secs, hw in [("1 min 2fps 448x448", 60, (16, 16)), ("10 min 1.28fps 448x448", 600, (16, 16)), ("1 h 0.213fps 224x224", 3600, (8, 8))]:
    fps_eff = min(secs * 2, 768) / secs
    grids = min(secs * 2, 768) // 2
    ids = time_ids(grids, fps_eff)
    R["text_start_after_video"][label] = {"grids": grids, "max_time_id": ids[-1], "max_spatial_id": hw[0] - 1,
                                          "time_dominates": ids[-1] > hw[0] - 1, "next_text_pos_offset": max(ids[-1], hw[0] - 1) + 1,
                                          "tokens_in_video": grids * hw[0] * hw[1]}

# ---- 4. 파라미터 수 --------------------------------------------------------
def vit_params(v):
    d, m, depth, out = v["hidden_size"], v["intermediate_size"], v["depth"], v["out_hidden_size"]
    patch = 3 * 2 * v["patch_size"] ** 2 * d  # Conv3d, bias 없음
    blk = (3 * d * d + 3 * d) + (d * d + d) + (3 * d * m + 2 * m + d) + 2 * d  # qkv+proj, SwiGLU 3행렬(+bias), RMSNorm 2
    merger_in = d * 4
    merger = d + (merger_in * merger_in + merger_in) + (merger_in * out + out)
    return {"patch_embed": patch, "blocks": depth * blk, "merger": merger, "total": patch + depth * blk + merger}


def llm_params(c):
    h, I, L, nh, nkv, V = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"]
    hd = h // nh
    layer = (h * h + h) + 2 * (h * nkv * hd + nkv * hd) + h * h + 3 * h * I + 2 * h
    emb = V * h
    head = 0 if c["tie_word_embeddings"] else V * h
    return {"per_layer": layer, "layers": L * layer, "embed": emb, "lm_head": head, "final_norm": h, "total": L * layer + emb + head + h,
            "non_embedding": L * layer + h}


HUB_TOTAL = {"3B": 3754622976, "7B": 8292166656, "72B": 73410777344}
R["params"] = {}
for sz in ["3B", "7B", "72B"]:
    c = CONFIGS[sz]
    v, l = vit_params(c["vision_config"]), llm_params(c)
    tot = v["total"] + l["total"]
    # 논문 표 1 값으로 계산했을 때
    paper_ff = {"3B": 4864, "7B": 18944, "72B": 29568}[sz]
    c2 = dict(c, intermediate_size=paper_ff)
    v2 = dict(c["vision_config"], intermediate_size=3456)
    tot_paper = vit_params(v2)["total"] + llm_params(c2)["total"]
    R["params"][sz] = {"vit": v, "llm": l, "total": tot, "hub_total": HUB_TOTAL[sz], "diff_vs_hub": tot - HUB_TOTAL[sz],
                       "total_if_table1_values": tot_paper, "diff_table1_vs_hub": tot_paper - HUB_TOTAL[sz],
                       "vit_intermediate_hub": c["vision_config"]["intermediate_size"], "llm_intermediate_hub": c["intermediate_size"],
                       "vit_over_llm_flops_per_token": 2 * v["blocks"] / (2 * l["non_embedding"])}
# 표 1 vs Hub 불일치
R["table1_vs_hub"] = [
    {"field": "3B LLM Intermediate Size", "paper": 4864, "hub": 11008},
    {"field": "3B/7B ViT Intermediate Size", "paper": 3456, "hub": 3420},
    {"field": "72B ViT Intermediate Size", "paper": 3456, "hub": 3456},
    {"field": "Vocabulary Size", "paper": 151646, "hub": "151936 (3B), 152064 (7B, 72B) = 임베딩 행렬 크기. 151646은 토크나이저 어휘"},
]
# 표 1 값 4864는 Qwen2.5-0.5B의 값(= 0.5B의 hidden 896, I 4864)과 같은 수. 단정하지 않고 일치만 적는다.

R["vision_token_dim_check"] = {"merger_in_per_token_dim": 4 * 1280, "7B_out": 3584}
OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps({k: R[k] for k in ["video_cap", "table1_vs_hub", "one_hour_768frames", "text_start_after_video"]}, ensure_ascii=False, indent=1))
for sz, p in R["params"].items():
    print(sz, "ViT", p["vit"]["total"], "LLM", p["llm"]["total"], "sum", p["total"], "hub", p["hub_total"], "diff", p["diff_vs_hub"], "| table1값 diff", p["diff_table1_vs_hub"])
for n, r in R["image_tokens"].items():
    print(n, r["hub_default(max 16384토큰)"]["llm_tokens"], r["code_default(max 1280토큰)"]["llm_tokens"])
