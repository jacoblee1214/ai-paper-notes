"""Qwen3-VL 구조·토큰·파라미터·계산량 산술 (표준 라이브러리 + numpy, 수 초, 모델 실행 없음).

공식 코드를 실행하지 않는다. 입력은 (1) Hub config.json과 preprocessor 설정 값(아래 LLM, VIT, Q25 상수에 옮겨 적음), (2) transformers main과 qwen-vl-utils를 정적으로 읽고
같은 규칙을 다시 쓴 것(smart_resize와 영상 토큰 규칙은 qwen-vl-utils, Apache-2.0을 읽고 다시 씀), (3) 논문 본문의 수치이다.

실행: python3 analysis/arith.py   (결과: analysis/arith_results.json)
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("arith_results.json")
R = {}

# ----------------------------------------------------------------------------
# Hub config.json 값 (2026-12-25 조회)
# ----------------------------------------------------------------------------
LLM = {
    # name: (hidden, inter, layers, heads, kv_heads, head_dim, vocab, tied, moe(experts, topk, moe_inter) | None)
    "Qwen3-VL-2B": (2048, 6144, 28, 16, 8, 128, 151936, True, None),
    "Qwen3-VL-4B": (2560, 9728, 36, 32, 8, 128, 151936, True, None),
    "Qwen3-VL-8B": (4096, 12288, 36, 32, 8, 128, 151936, False, None),
    "Qwen3-VL-32B": (5120, 25600, 64, 64, 8, 128, 151936, False, None),
    "Qwen3-VL-30B-A3B": (2048, 6144, 48, 32, 4, 128, 151936, False, (128, 8, 768)),
    "Qwen3-VL-235B-A22B": (4096, 12288, 94, 64, 4, 128, 151936, False, (128, 8, 1536)),
}
# ViT: (depth, hidden, inter, heads, out_hidden, deepstack indexes)
VIT = {
    "Qwen3-VL-2B": (24, 1024, 4096, 16, 2048, [5, 11, 17]),
    "Qwen3-VL-4B": (24, 1024, 4096, 16, 2560, [5, 11, 17]),
    "Qwen3-VL-8B": (27, 1152, 4304, 16, 4096, [8, 16, 24]),
    "Qwen3-VL-32B": (27, 1152, 4304, 16, 5120, [8, 16, 24]),
    "Qwen3-VL-30B-A3B": (27, 1152, 4304, 16, 2048, [8, 16, 24]),
    "Qwen3-VL-235B-A22B": (27, 1152, 4304, 16, 4096, [8, 16, 24]),
}
HUB_TOTAL = {  # HF API safetensors.total
    "Qwen3-VL-2B": 2127532032, "Qwen3-VL-4B": 4437815808, "Qwen3-VL-8B": 8767123696,
    "Qwen3-VL-32B": 33357390064, "Qwen3-VL-30B-A3B": 31070754032, "Qwen3-VL-235B-A22B": 235670022896,
    "Qwen2.5-VL-7B": 8292166656, "Qwen2.5-VL-72B": 73410777344,
}
# Qwen2.5-VL: ViT 32층 1280, SwiGLU(inter 3420, 7B) / 3456(72B), RMSNorm, 창 어텐션
Q25 = {
    "Qwen2.5-VL-7B": dict(llm=(3584, 18944, 28, 28, 4, 128, 152064, False), vit=(32, 1280, 3420, 16, 3584)),
    "Qwen2.5-VL-72B": dict(llm=(8192, 29568, 80, 64, 8, 128, 152064, False), vit=(32, 1280, 3456, 16, 8192)),
}


# ----------------------------------------------------------------------------
# 1. 위치 인코딩: 축별 주파수 배정 (식 검산, 모델 실행 없음)
# ----------------------------------------------------------------------------
def axis_index_sets(layout, section, half=64):
    """각 축(t,h,w)이 받는 회전쌍 번호(0..half-1). 번호가 작을수록 고주파."""
    if layout == "chunk":  # Qwen2-VL / Qwen2.5-VL: [16,24,24]를 순서대로 자름
        a = np.cumsum([0] + list(section))
        return {ax: list(range(a[i], a[i + 1])) for i, ax in enumerate("thw")}
    # interleaved: transformers Qwen3VLTextRotaryEmbedding.recomposition_frequencies
    owner = np.zeros(half, dtype=int)  # 기본은 t
    for dim, offset in enumerate((1, 2), start=1):
        length = section[dim] * 3
        owner[offset:length:3] = dim
    return {ax: [i for i in range(half) if owner[i] == k] for k, ax in enumerate("thw")}


def spectrum(theta, head_dim=128):
    i = np.arange(head_dim // 2)
    return theta ** (-2.0 * i / head_dim)  # omega_i


def rope_report():
    out = {}
    for name, layout, section, theta in [
        ("Qwen2.5-VL (chunk [16,24,24], theta=1e6)", "chunk", [16, 24, 24], 1e6),
        ("Qwen3-VL (interleaved [24,20,20], theta=5e6)", "interleaved", [24, 20, 20], 5e6),
    ]:
        sets = axis_index_sets(layout, section)
        om = spectrum(theta)
        res = {}
        for ax, idx in sets.items():
            w = om[idx]
            res[ax] = {
                "pairs": len(idx),
                "idx_head": idx[:6],
                "omega_max": float(w.max()), "omega_min": float(w.min()),
                "wavelength_min": float(2 * math.pi / w.max()), "wavelength_max": float(2 * math.pi / w.min()),
                "mean_log10_omega": float(np.log10(w).mean()),
                "pairs_with_wavelength_gt": {str(L): int((2 * math.pi / w > L).sum()) for L in (128, 1024, 8192, 65536, 262144)},
                # 가장 느린 쌍의 1/4 주기: 이 간격까지는 그 쌍이 위치 차이에 단조 반응
                "quarter_period_of_slowest": float(math.pi / 2 / w.min()),
            }
        out[name] = res
    # 검증: 세 축의 쌍 번호가 겹치지 않고 합이 64
    for name, res in out.items():
        tot = sum(v["pairs"] for v in res.values())
        assert tot == 64, (name, tot)
    # Qwen3 interleaved 번호 확인(코드: h=1,4,...,58 / w=2,5,...,59 / t=0,3,...,57 + 60..63)
    s3 = axis_index_sets("interleaved", [24, 20, 20])
    assert s3["h"] == list(range(1, 60, 3)) and s3["w"] == list(range(2, 60, 3))
    assert s3["t"] == list(range(0, 60, 3)) + [60, 61, 62, 63]
    out["interleaved_t_indices"] = s3["t"]
    # Qwen2.5-VL의 시간 번호: 절대 시간 정렬, 2 ID/초(tokens_per_second=2, config), 1시간 영상
    out["q25_t_id_span_1h_video"] = 3600 * 2
    return out


# ----------------------------------------------------------------------------
# 2. 토큰 수 (smart_resize 재구현: qwen-vl-utils 규칙)
# ----------------------------------------------------------------------------
def smart_resize(h, w, factor, min_pixels, max_pixels):
    rb = lambda x: max(factor, round(x / factor) * factor)
    hb, wb = rb(h), rb(w)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = math.floor(h / beta / factor) * factor
        wb = math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def img_tokens(h, w, model):
    if model == "q3":  # patch 16, merge 2 -> 32 px/토큰, 최대 16384 토큰(Hub preprocessor longest_edge=16777216)
        f, mx, mn = 32, 16384 * 32 * 32, 4 * 32 * 32
    else:  # q25: patch 14, merge 2 -> 28 px/토큰, max_pixels=12845056(Hub) = 16384*28^2
        f, mx, mn = 28, 12845056, 3136
    hb, wb = smart_resize(h, w, f, mn, mx)
    return (hb // f) * (wb // f), (hb, wb)


def token_report():
    out = {}
    cases = [(224, 224), (448, 448), (480, 640), (720, 1280), (1080, 1920), (2160, 3840), (3024, 4032)]
    rows = []
    for h, w in cases:
        t3, s3 = img_tokens(h, w, "q3")
        t25, s25 = img_tokens(h, w, "q25")
        rows.append({"hw": [h, w], "q3_tokens": t3, "q3_size": list(s3), "q25_tokens": t25, "q25_size": list(s25), "ratio": round(t3 / t25, 3)})
    out["image"] = rows
    out["pixel_per_token"] = {"q3": 32 * 32, "q25": 28 * 28, "ideal_ratio_same_resolution": (28 / 32) ** 2}
    out["image_max"] = {"q3_pixels": 16384 * 1024, "q25_pixels": 12845056, "q3_tokens": 16384, "q25_tokens": 12845056 // 784}

    # 영상: qwen-vl-utils.fetch_video (정적으로 읽은 규칙)
    def video(nframes_in, h, w, model_seq_len, max_frames, fps_sample, duration_s, max_tok_per_frame=768, min_tok=128):
        f = 32
        n = min(int(duration_s * fps_sample), max_frames)
        n = max(n // 2 * 2, 2)
        total_pixels = model_seq_len * f * f * 0.9
        vmax = max_tok_per_frame * f * f
        vmin = min_tok * f * f
        mp = max(min(vmax, total_pixels / n * 2), int(vmin * 1.05))
        hb, wb = smart_resize(h, w, f, vmin, int(mp))
        per_group = (hb // f) * (wb // f)
        groups = n // 2
        return {"frames": n, "eff_fps": n / duration_s, "tokens_per_group": per_group, "groups": groups, "video_tokens": per_group * groups, "frame_size": [hb, wb]}

    vid = {}
    for label, dur in [("30s", 30), ("5min", 300), ("15min", 900), ("30min", 1800), ("60min", 3600), ("120min", 7200)]:
        vid[label] = {
            # qwen-vl-utils 기본값: MODEL_SEQ_LEN=128000, FPS_MAX_FRAMES=768, 2 fps
            "default_128k_768f": video(0, 1080, 1920, 128000, 768, 2.0, dur),
            # 논문 평가 설정(§5.9): 프레임 2048 상한, 비디오 토큰 총 224K 이하, 프레임당 상한 640. MODEL_SEQ_LEN을 224K/0.9로 둔 근사
            "paper_224k_2048f": video(0, 1080, 1920, 224_000 / 0.9, 2048, 2.0, dur, max_tok_per_frame=640),
        }
    out["video_q3_rules"] = vid

    # 위치 번호 폭: get_rope_index는 프레임 묶음(t=1)마다 시각 토큰의 세 축을 모두 시작 위치 + 격자 번호로 두고,
    # 묶음 뒤 시작 위치 = 시작 + max(격자 높이, 격자 너비). 타임스탬프·<vision_start>·<vision_end>는 텍스트 토큰이라 1씩 증가.
    pos = {}
    for label in ("30min", "60min", "120min"):
        g = vid[label]["paper_224k_2048f"]
        gh, gw = g["frame_size"][0] // 32, g["frame_size"][1] // 32
        pos[label] = {}
        for ts in (4, 6, 8):  # 타임스탬프 문자열 토큰 수 가정(토크나이저로 세지 않음)
            ids_per_group = ts + 2 + max(gh, gw)
            toks_per_group = ts + 2 + g["tokens_per_group"]
            pos[label][f"ts={ts}"] = {"grid": [gh, gw], "ids_per_group": ids_per_group, "tokens_per_group": toks_per_group,
                                       "id_span": ids_per_group * g["groups"], "token_total": toks_per_group * g["groups"],
                                       "compression": round(toks_per_group / ids_per_group, 2)}
    # NIAH 2시간(1 FPS, 7200프레임 = 3600묶음, 묶음당 약 291토큰): 정사각 격자 근사
    for ts in (4, 6, 8):
        vis = 291.3 - ts - 2
        side = math.ceil(math.sqrt(vis))
        ids = ts + 2 + side
        pos.setdefault("niah_120min_1fps", {})[f"ts={ts}"] = {"vision_tokens_per_group": round(vis, 1), "grid_side": side, "ids_per_group": ids,
                                                             "id_span": ids * 3600, "token_total": round(291.3 * 3600), "compression": round(291.3 / ids, 2)}
    out["position_id_extent"] = pos

    # 공식 평가 스크립트(evaluation/VideoMME/infer_*.sh): fps 2, 프레임 4–512, 프레임당 max_pixels 401,408, total_pixels 19,267,584
    def official_script(dur_s, h=1080, w=1920):
        n = min(max(round(dur_s) * 2, 4), 512)
        n = n // 2 * 2
        total_pixels, max_pixels, min_pixels = 19_267_584, 401_408, 3584
        mp = max(min(max_pixels, total_pixels / n * 2), int(min_pixels * 1.05))
        hb, wb = smart_resize(h, w, 32, min_pixels, int(mp))
        g = (hb // 32) * (wb // 32)
        return {"frames": n, "tokens_per_group": g, "groups": n // 2, "video_tokens": g * (n // 2), "frame_size": [hb, wb]}
    out["official_eval_script_videomme"] = {lab: official_script(d) for lab, d in [("1min", 60), ("5min", 300), ("15min", 900), ("60min", 3600)]}
    out["official_eval_script_budget_vs_paper"] = {"total_tokens_32px": 19_267_584 / 1024, "paper_total": 224_000, "ratio_tokens": 224_000 / (19_267_584 / 1024),
                                                  "frames_ratio": 2048 / 512, "per_frame_max_tokens_32px": 401_408 / 1024}
    # Qwen2.5-VL 평가: 프레임 768 상한, 비디오 토큰 24,576 이하 (Qwen2.5-VL 보고서 §3.3.4)
    q25 = {}
    for label, dur in [("5min", 300), ("15min", 900), ("30min", 1800), ("60min", 3600)]:
        n = min(int(dur * 2), 768)
        groups = n // 2
        q25[label] = {"frames": n, "groups": groups, "tokens_per_group_cap": 24576 / groups, "total_cap": 24576}
    out["video_q25_eval_cap"] = q25
    out["video_budget_ratio"] = {
        "tokens": 224_000 / 24_576, "frames": 2048 / 768,
        "tokens_per_group_at_max_frames_q3": 224_000 / 1024, "tokens_per_group_at_max_frames_q25": 24_576 / 384,
    }
    # 프레임당 상한 640 토큰이 실제로 걸리는 최대 프레임 수: 224K/(n/2) >= 640 -> n <= 700
    out["per_frame_cap_binds_until_frames"] = 2 * 224_000 / 640
    # NIAH (그림 3): 15분 128k, 30분 256k, 60분 512k, 90분 768k, 120분 1024k, 1 FPS
    niah = {}
    for K in (1000, 1024):
        for mins, kk in [(15, 128), (30, 256), (60, 512), (90, 768), (120, 1024)]:
            frames = mins * 60
            niah[f"K={K},{mins}min"] = round(kk * K / frames, 2)
    out["niah_tokens_per_frame_at_1fps"] = niah
    out["niah_tokens_per_group_if_K1024"] = round(256 * 1024 / 1800 * 2, 1)
    out["niah_cells"] = {"durations": 15, "depths": 6, "cells": 90, "extrapolation_cells": 9 * 6}
    # 학습 토큰 예산
    out["pretrain_tokens"] = {
        "q3": {"S0": 67e9, "S1": 1e12, "S2": 1e12, "S3": 100e9, "sum": 67e9 + 2e12 + 100e9},
        "q25": {"stage1": 1.5e12, "stage2": 2e12, "stage3": 0.6e12, "sum": 4.1e12},
    }
    out["pretrain_tokens"]["ratio_q3_over_q25"] = out["pretrain_tokens"]["q3"]["sum"] / 4.1e12
    out["sft"] = {"q3_total": 1.2e6, "q3_text_frac": 1 / 3, "q3_mm": 0.8e6, "q25_total": 2.0e6, "q25_mm": 1.0e6}
    # 문서에 쓰인 규모 합 검산
    out["doc_counts"] = {"ocr_multilingual_10_plus_29": 10 + 29, "pdf_3M_over_10_types": 3e6 / 10, "stem_perception_1M_plus_2M_plus_6M": 1e6 + 2e6 + 6e6}
    return out


# ----------------------------------------------------------------------------
# 3. 파라미터
# ----------------------------------------------------------------------------
def vit_params(depth, h, inter, out_hidden, patch=16, tp=2, pos=2304, swiglu=False, layernorm=True, nds=3, merge=2):
    pe = 3 * tp * patch * patch * h + h
    pos_e = pos * h
    mlp = (3 * h * inter) if swiglu else (2 * h * inter + inter + h)
    attn = 3 * h * h + 3 * h + h * h + h
    norms = 4 * h if layernorm else 2 * h
    blocks = depth * (attn + mlp + norms)
    m_in = h * merge * merge
    lin = m_in * m_in + m_in + m_in * out_hidden + out_hidden  # fc1 + fc2 (편향 포함)
    merger_main = lin + 2 * h  # 주 병합기: LayerNorm(h) (use_postshuffle_norm=False)
    merger_ds = lin + 2 * m_in  # DeepStack 병합기: LayerNorm(4h) (use_postshuffle_norm=True)
    mergers_total = merger_main + nds * merger_ds
    return {"patch_embed": pe, "pos_embed": pos_e, "blocks": blocks, "merger_one": merger_ds, "merger_main": merger_main,
            "mergers_total": mergers_total, "vit_core": pe + pos_e + blocks, "vit_plus_mergers": pe + pos_e + blocks + mergers_total}


def llm_params(c):
    hidden, inter, L, heads, kv, hd, vocab, tied, moe = c
    q = hidden * heads * hd
    k = hidden * kv * hd
    attn = q + 2 * k + heads * hd * hidden + 2 * hd  # q,k,v,o + q_norm, k_norm
    norms = 2 * hidden
    if moe:
        e, topk, mi = moe
        mlp = e * 3 * hidden * mi + hidden * e  # 전문가 + 라우터
        mlp_active = topk * 3 * hidden * mi + hidden * e
    else:
        mlp = 3 * hidden * inter
        mlp_active = mlp
    layer = attn + norms + mlp
    layer_active = attn + norms + mlp_active
    emb = vocab * hidden
    head = 0 if tied else vocab * hidden
    total = L * layer + emb + head + hidden
    active = L * layer_active + emb + head + hidden
    return {"total": total, "active": active, "non_embedding": L * layer + hidden, "non_embedding_active": L * layer_active + hidden, "embedding": emb, "lm_head": head}


def param_report():
    out = {}
    for name, c in LLM.items():
        d, h, inter, heads, o, ds = VIT[name][0], VIT[name][1], VIT[name][2], VIT[name][3], VIT[name][4], VIT[name][5]
        v = vit_params(d, h, inter, o)
        l = llm_params(c)
        total = v["vit_plus_mergers"] + l["total"]
        out[name] = {"vit": v, "llm": l, "total_ours": total, "total_hub": HUB_TOTAL[name], "diff": total - HUB_TOTAL[name],
                     "diff_pct": 100 * (total - HUB_TOTAL[name]) / HUB_TOTAL[name]}
    for name, c in Q25.items():
        v = vit_params(c["vit"][0], c["vit"][1], c["vit"][2], c["vit"][4], patch=14, pos=0, swiglu=True, layernorm=False, nds=0)
        # Qwen2.5 ViT: RMSNorm(가중치만), qkv/proj/MLP 편향 있음(SwiGLU: gate,up,down 모두 편향 있음) -> 근사
        h, inter = c["vit"][1], c["vit"][2]
        mlp_b = 3 * h * inter + 2 * inter + h
        attn = 3 * h * h + 3 * h + h * h + h
        blocks = c["vit"][0] * (attn + mlp_b + 2 * h)
        pe = 3 * 2 * 14 * 14 * h
        m_in = h * 4
        merger = m_in * m_in + m_in + m_in * c["vit"][4] + c["vit"][4] + h  # RMSNorm(h) 가중치
        l = llm_params(c["llm"] + (None,))
        # Qwen2.5 LLM은 QK norm 없음, q/k/v 편향 있음
        hidden, _, L, heads, kv, hd, _, _ = c["llm"]
        l["total"] += L * (heads * hd + 2 * kv * hd) - L * 2 * hd
        total = pe + blocks + merger + l["total"]
        out[name] = {"vit_core": pe + blocks, "merger": merger, "llm_total": l["total"], "total_ours": total, "total_hub": HUB_TOTAL[name],
                     "diff": total - HUB_TOTAL[name], "diff_pct": 100 * (total - HUB_TOTAL[name]) / HUB_TOTAL[name]}
    return out


# ----------------------------------------------------------------------------
# 4. 계산량: ViT 어텐션(전체 대 창)과 DeepStack 오버헤드
# ----------------------------------------------------------------------------
def vit_flops(n_patches, depth, h, inter, seg, swiglu=False, window_layers=None, win_patches=64):
    """곱셈-덧셈=2 FLOPs. seg: 전체 어텐션 구간 길이(이미지 하나 = n_patches).
    창 어텐션 층은 창당 win_patches 패치 안에서만 어텐션."""
    mlp_w = (3 * h * inter) if swiglu else (2 * h * inter)
    lin = 2 * n_patches * (4 * h * h + mlp_w)
    attn_full = 4 * n_patches * seg * h
    attn_win = 4 * n_patches * win_patches * h
    if window_layers is None:
        return depth * (lin + attn_full), depth * lin, depth * attn_full
    n_full = depth - window_layers
    return depth * lin + n_full * attn_full + window_layers * attn_win, depth * lin, n_full * attn_full + window_layers * attn_win


def flops_report():
    out = {}
    # LLM prefill FLOPs: 2*P_nonemb*T + 2*L*T^2*d_q (인과 마스크로 어텐션 절반)
    def llm_prefill(name, T):
        c = LLM[name]
        l = llm_params(c)
        hidden, inter, L, heads, kv, hd = c[:6]
        return 2 * l["non_embedding_active"] * T + 2 * L * T * T * heads * hd

    rows = []
    for T in (256, 1024, 4096, 16384):  # LLM에 들어가는 시각 토큰 수
        N3 = 4 * T  # Qwen3 패치 수
        v3, lin3, att3 = vit_flops(N3, 27, 1152, 4304, seg=N3)
        v25, lin25, att25 = vit_flops(N3, 32, 1280, 3420, seg=N3, swiglu=True, window_layers=28)
        row = {"visual_tokens": T, "patches": N3,
               "q3_vit_flops": v3, "q3_vit_attn_share": att3 / v3,
               "q25_vit_flops": v25, "q25_vit_attn_share": att25 / v25,
               "ratio_q3_over_q25": v3 / v25}
        for name in ("Qwen3-VL-2B", "Qwen3-VL-8B", "Qwen3-VL-32B"):
            d = VIT[name]
            vv, _, _ = vit_flops(N3, d[0], d[1], d[2], seg=N3)
            row[f"{name}_vit_over_llm_prefill"] = vv / llm_prefill(name, T)
        rows.append(row)
    out["vit_flops_by_tokens"] = rows

    # DeepStack: 병합기 3개 추가 + LLM 앞 3개 층에서 시각 토큰 위치에 덧셈
    ds = {}
    for name in ("Qwen3-VL-2B", "Qwen3-VL-8B", "Qwen3-VL-32B", "Qwen3-VL-30B-A3B", "Qwen3-VL-235B-A22B"):
        d = VIT[name]
        h, o = d[1], d[4]
        m_in = 4 * h
        merger_flops_per_token = 2 * (m_in * m_in + m_in * o)  # 시각 토큰(병합 후) 하나당
        l = llm_params(LLM[name])
        per_tok_llm = 2 * l["non_embedding_active"]
        ds[name] = {"merger_params": vit_params(d[0], h, d[2], o)["merger_one"], "extra_params_3_mergers": 3 * vit_params(d[0], h, d[2], o)["merger_one"],
                    "extra_flops_per_visual_token": 3 * merger_flops_per_token, "llm_flops_per_token": per_tok_llm,
                    "extra_over_llm": 3 * merger_flops_per_token / per_tok_llm,
                    "extra_context_tokens": 0}
    out["deepstack_overhead"] = ds
    return out


if __name__ == "__main__":
    R["rope"] = rope_report()
    R["tokens"] = token_report()
    R["params"] = param_report()
    R["flops"] = flops_report()
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    # 짧은 요약 출력
    for name, res in R["rope"].items():
        if isinstance(res, dict) and "t" in res:
            print(name)
            for ax, v in res.items():
                print(f"  {ax}: pairs={v['pairs']} omega=[{v['omega_min']:.2e},{v['omega_max']:.2e}] wavelength_max={v['wavelength_max']:.3g} quarter={v['quarter_period_of_slowest']:.3g}")
    for r in R["tokens"]["image"]:
        print(r)
    for k, v in R["params"].items():
        print(k, f"ours={v['total_ours']/1e9:.3f}B hub={v['total_hub']/1e9:.3f}B diff={v['diff_pct']:+.2f}%")
    for r in R["flops"]["vit_flops_by_tokens"]:
        print(r["visual_tokens"], f"q3/q25 ViT FLOPs={r['ratio_q3_over_q25']:.2f}", f"attn share q3={r['q3_vit_attn_share']:.2f} q25={r['q25_vit_attn_share']:.2f}")
    print(json.dumps(R["tokens"]["video_q3_rules"], indent=0)[:1500])
