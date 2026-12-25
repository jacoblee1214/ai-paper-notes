"""LLaVA-OneVision의 시각 토큰 수, 파라미터, 계산량 산술 (표준 라이브러리만, 수 초). 공식 코드는 실행하지 않는다.

- AnyRes 토큰 수는 공식 코드(LLaVA-NeXT `llava/mm_utils.py`의 select_best_resolution, `llava/model/llava_arch.py`의
  prepare_inputs_labels_for_multimodal의 anyres_max_9 + spatial_unpad 경로와 unpad_image)를 같은 규칙으로 다시 쓴 것이다.
- 논문 식 (2)를 글자 그대로 구현한 값(per_crop_eq2)과 코드 규칙 값(code)을 나란히 둔다.
- 파라미터 수는 Hugging Face Hub의 config.json(Qwen2-0.5B/7B/72B-Instruct, google/siglip-so400m-patch14-384, 각 1 KB 미만)에서 가져온 값으로 센다.
- 시각 인코더는 코드의 SigLipVisionTower.load_model이 마지막 층을 지우고(`del ...layers[-1:]`) head를 Identity로 바꾸므로 26층으로 센다.

실행: python3 analysis/token_arith.py   (결과: analysis/token_results.json)
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("token_results.json")
R = {}

P = 384            # SigLIP 입력 한 변
G = 27             # 384 / 14
UNIT = G           # 코드의 unit = image_feature.shape[2] = 27
T0 = G * G         # 729
MAX_PATCHES = 9    # anyres_max_9
PINPOINTS = [(i * P, j * P) for i in range(1, 7) for j in range(1, 7)]  # "(1x1),...,(6x6)" -> (width, height)


# ---- 1. AnyRes (코드 규칙) ---------------------------------------------------------------
def select_best_resolution(original_size, possible):
    ow, oh = original_size
    best, max_eff, min_waste = None, 0, float("inf")
    for w, h in possible:
        s = min(w / ow, h / oh)
        dw, dh = int(ow * s), int(oh * s)
        eff = min(dw * dh, ow * oh)
        waste = w * h - eff
        if eff > max_eff or (eff == max_eff and waste < min_waste):
            max_eff, min_waste, best = eff, waste, (w, h)
    return best


def unpad_hw(cur_h, cur_w, ow, oh):
    """unpad_image의 출력 (높이, 너비). 입력 텐서는 (C, cur_h, cur_w), original_size=(ow, oh)."""
    if ow / oh > cur_w / cur_h:
        sf = cur_w / ow
        new_h = int(oh * sf)
        pad = (cur_h - new_h) // 2
        return cur_h - 2 * pad, cur_w
    sf = cur_h / oh
    new_w = int(ow * sf)
    pad = (cur_w - new_w) // 2
    return cur_h, cur_w - 2 * pad


def anyres_code(W, H):
    bw, bh = select_best_resolution((W, H), PINPOINTS)
    npw, nph = bw // P, bh // P
    h, w = nph * G, npw * G
    h, w = unpad_hw(h, w, W, H)
    times = math.sqrt(h * w / (MAX_PATCHES * UNIT ** 2))
    interp = times > 1.1
    if interp:
        h, w = int(h // times), int(w // times)
    grid_tokens = h * (w + 1)          # 행마다 image_newline 1개
    return {"grid": (npw, nph), "crops_encoded": npw * nph + 1, "h": h, "w": w, "interpolated": interp,
            "llm_tokens": T0 + grid_tokens}


def anyres_eq2(W, H, tau=T0 * 10):
    """논문 식 (2)를 글자 그대로: L=(ab+1)T, L>tau이면 T_new = tau/(ab+1). 구성은 select_best_resolution과 같은 것을 쓴다."""
    bw, bh = select_best_resolution((W, H), PINPOINTS)
    ab = (bw // P) * (bh // P)
    L = (ab + 1) * T0
    tnew = T0 if L <= tau else tau / (ab + 1)
    return {"ab": ab, "tokens": (ab + 1) * tnew}


sizes = {
    "384x384": (384, 384), "640x480": (640, 480), "768x768": (768, 768), "1024x768": (1024, 768),
    "1280x720": (1280, 720), "1920x1080": (1920, 1080), "2304x2304": (2304, 2304), "4032x3024": (4032, 3024),
    "3000x500 (파노라마)": (3000, 500), "500x3000 (세로 띠)": (500, 3000), "100x100": (100, 100),
}
R["anyres_examples"] = {}
for name, (W, H) in sizes.items():
    c = anyres_code(W, H)
    e = anyres_eq2(W, H)
    R["anyres_examples"][name] = {"grid_wxh": c["grid"], "vit_crops": c["crops_encoded"], "code_llm_tokens": c["llm_tokens"],
                                  "interpolated": c["interpolated"], "eq2_tokens": round(e["tokens"], 1)}

# 광범위 스캔: 코드 규칙의 최대/최소 토큰
mx = (0, None)
mn = (10 ** 9, None)
cnt = 0
over7290 = 0
vit_max = 0
for W in list(range(64, 6001, 61)):
    for H in list(range(64, 6001, 61)):
        if max(W, H) / min(W, H) > 30:
            continue
        c = anyres_code(W, H)
        cnt += 1
        t = c["llm_tokens"]
        over7290 += t > 7290
        vit_max = max(vit_max, c["crops_encoded"])
        if t > mx[0]:
            mx = (t, (W, H, c["grid"], c["h"], c["w"], c["interpolated"]))
        if t < mn[0]:
            mn = (t, (W, H, c["grid"], c["h"], c["w"], c["interpolated"]))
R["anyres_scan"] = {"grid": "W,H in 64..6000 step 61, 종횡비 30 이하", "n_sizes": cnt, "max_tokens": mx[0], "max_at": mx[1],
                    "min_tokens": mn[0], "min_at": mn[1], "n_over_7290": over7290, "frac_over_7290": over7290 / cnt,
                    "max_vit_crops": vit_max,
                    "paper_fig3_single_image_max": (1 + 9) * T0}
# 이론 최대: 보간 없음 경계 times=1.1 -> 면적 1.21 * 9 * 729
R["anyres_theory"] = {"area_no_interp_max_tokens": int(1.1 ** 2 * MAX_PATCHES * UNIT ** 2), "interp_target_tokens": MAX_PATCHES * UNIT ** 2,
                      "note": "times<=1.1이면 보간하지 않으므로 격자 토큰이 최대 1.21*6561=7939까지 간다"}

# ---- 2. 영상과 다중 이미지 -------------------------------------------------------------
pool = math.ceil(G / 2)          # get_2dPool: bilinear, size=ceil(27/2)=14
per_frame = pool * pool          # 196
R["video"] = {"pool_grid": pool, "tokens_per_frame": per_frame, "newline_tokens": "one_token 모드: 영상 전체에 1개"}
R["video"]["by_frames"] = {str(f): {"tokens_196": f * per_frame + 1, "tokens_729_no_pool": f * T0 + 1} for f in (8, 10, 16, 32, 64, 96, 128)}
CTX = 32768
R["video"]["max_frames_in_32768"] = {"text_reserve_1024": (CTX - 1024 - 1) // per_frame, "text_reserve_4096": (CTX - 4096 - 1) // per_frame,
                                     "no_pool_text_reserve_1024": (CTX - 1024 - 1) // T0}
R["multi_image"] = {"per_image_tokens": T0 + 1, "max12": 12 * (T0 + 1), "paper_fig3": 12 * T0,
                    "note": "코드는 다중 이미지를 pad 모드(expand2square, 평균색)로 384x384 한 장씩 넣고 패딩 토큰을 지우지 않는다(단일 이미지 경로의 image_newline 1개 추가)"}
R["fig3_balance"] = {"single_paper": 7290, "multi_paper": 8748, "video_paper": 6272,
                     "max_over_min_paper": 8748 / 6272,
                     "single_code_max_scan": mx[0], "multi_code": 12 * (T0 + 1), "video_code": 32 * per_frame + 1}

# ---- 3. 파라미터 --------------------------------------------------------------------------
def qwen2_params(h, L, inter, heads, kv, vocab, tie):
    hd = h // heads
    attn = h * h + h + 2 * (h * kv * hd + kv * hd) + h * h          # q(b), k(b), v(b), o(no b)
    mlp = 3 * h * inter
    norms = 2 * h
    layer = attn + mlp + norms
    emb = vocab * h
    total = L * layer + emb + h + (0 if tie else emb)
    matmul = L * (attn + mlp)
    return {"total": total, "nonemb_matmul": matmul, "layer": layer, "emb": emb}


LM = {
    "0.5B": qwen2_params(896, 24, 4864, 14, 2, 151936, True),
    "7B": qwen2_params(3584, 28, 18944, 28, 4, 152064, False),
    "72B": qwen2_params(8192, 80, 29568, 64, 8, 152064, False),
}
HID = {"0.5B": 896, "7B": 3584, "72B": 8192}
LAYERS = {"0.5B": 24, "7B": 28, "72B": 80}


def siglip_params(layers):
    d, m = 1152, 4304
    layer = 4 * (d * d + d) + (d * m + m) + (m * d + d) + 4 * d
    patch = 3 * 14 * 14 * d + d
    pos = 729 * d
    post_ln = 2 * d
    return {"layer": layer, "total": layers * layer + patch + pos + post_ln}


VIT26 = siglip_params(26)
VIT27 = siglip_params(27)
head_params = 3 * 1152 * 1152 + 3 * 1152 + 1152 * 1152 + 1152 + 2 * 1152 + (1152 * 4304 + 4304) + (4304 * 1152 + 1152) + 1152  # MAP head 근사
R["vision_tower"] = {"layer_params": VIT26["layer"], "params_26_layers": VIT26["total"], "params_27_layers": VIT27["total"],
                     "map_head_approx": head_params, "params_27_plus_head": VIT27["total"] + head_params,
                     "note": "코드는 27층 중 마지막 층을 지우고 head를 Identity로 둔다. 학습 가능한 인코더는 26층이다"}


def mlp2x(d_in, d_out):
    return d_in * d_out + d_out + d_out * d_out + d_out


paper_t1 = {"0.5B": {"proj": 1.8e6, "total": 0.8e9}, "7B": {"proj": 20.0e6, "total": 8.0e9}, "72B": {"proj": 72.0e6, "total": 73.2e9}}
R["params"] = {}
for k in LM:
    proj = mlp2x(1152, HID[k])
    total = LM[k]["total"] + VIT26["total"] + proj
    R["params"][k] = {"lm": LM[k]["total"], "proj_formula": proj, "total_26": total, "total_27": LM[k]["total"] + VIT27["total"] + proj,
                      "paper_table1_proj": paper_t1[k]["proj"], "paper_table1_total": paper_t1[k]["total"],
                      "proj_diff_vs_paper": proj - paper_t1[k]["proj"], "total_diff_vs_paper": total - paper_t1[k]["total"]}

# ---- 4. 계산량 ----------------------------------------------------------------------------
def vit_flops(n_crops, layers=26, T=T0, d=1152):
    mm = 2 * VIT26["layer"] * layers * T                # 행렬곱 (층 파라미터 거의 전부가 행렬)
    att = 4 * layers * d * T * T                         # QK^T와 AV, 양방향
    return n_crops * (mm + att)


def lm_flops(k, T):
    mm = 2 * LM[k]["nonemb_matmul"] * T
    att = 2 * LAYERS[k] * HID[k] * T * T                 # 인과 마스크 (절반)
    return mm + att


scen = {
    "단일 이미지 (코드 최대 격자, 37 crop)": {"crops": 37, "llm_tokens": R["anyres_scan"]["max_tokens"]},
    "단일 이미지 (논문 그림 3, 37 crop)": {"crops": 37, "llm_tokens": 7290},
    "다중 이미지 12장": {"crops": 12, "llm_tokens": 12 * (T0 + 1)},
    "영상 32프레임": {"crops": 32, "llm_tokens": 32 * per_frame + 1},
    "영상 64프레임": {"crops": 64, "llm_tokens": 64 * per_frame + 1},
    "단일 이미지 기본 384x384 (2 crop)": {"crops": 2, "llm_tokens": anyres_code(384, 384)["llm_tokens"]},
}
R["flops"] = {}
for name, s in scen.items():
    v = vit_flops(s["crops"])
    R["flops"][name] = {"vit_tflops": v / 1e12, "llm_tokens": s["llm_tokens"]}
    for k in LM:
        f = lm_flops(k, s["llm_tokens"])
        R["flops"][name][f"llm_{k}_tflops"] = f / 1e12
        R["flops"][name][f"vit_share_{k}"] = v / (v + f)

# ---- 5. 같은 해상도의 Qwen2-VL 토큰 수 (비교용, qwen2_vl 분석의 규칙) -----------------------------
def qwen2vl_tokens(h, w, factor=28):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    return (hb // factor) * (wb // factor)


R["vs_qwen2vl"] = {"384x384_image_tokens": qwen2vl_tokens(384, 384), "video_tokens_per_frame_temporal_patch2": qwen2vl_tokens(384, 384) / 2,
                   "llava_ov_per_frame": per_frame,
                   "note": "Qwen2-VL은 14px 패치 2x2 병합, 영상은 시간 방향 2프레임을 한 토큰으로 묶는다(분석 `qwen2_vl` 03 참조)"}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str))
print(json.dumps({k: R[k] for k in ("anyres_scan", "fig3_balance", "params")}, ensure_ascii=False, indent=1, default=str)[:3500])
