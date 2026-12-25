"""ViT window attention 계산량 검산 (표준 라이브러리만, 수 초). 모델은 실행하지 않는다.

논문 §2.1.1: "windowed attention in most layers ... computational cost scales linearly with the number of patches",
"only four layers employ full self-attention", 창 112x112 (= 8x8 패치), 창 밖 가장자리는 패딩 없이 처리.

- 창 구성은 transformers v4.49.0 `get_window_index`와 같은 규칙: 병합 격자(h/2, w/2)를 4x4(= 패치 8x8) 칸으로 자르고
  가장자리 창은 작은 채로 둔다(패딩 토큰은 -100으로 빼므로 계산하지 않음).
- 전체 어텐션 층은 `cu_seqlens`가 격자 t마다 h*w로 끊긴다. 즉 영상에서도 프레임 묶음(2프레임) 사이에는 어텐션이 없다.
- FLOPs = 곱셈-덧셈 2회로 센다. 층당: 선형 2N(4d^2 + 3dm) (qkv 3d^2 + 출력 d^2 + SwiGLU 3dm), 어텐션 4d * sum(n_i^2) (QK^T와 AV).
  softmax, 노름, RoPE, 패치 임베딩, 병합기는 어텐션·선형에 비해 작아 뺀다(병합기는 아래에 따로 적음).
- 실제 속도(FlashAttention, 커널 효율, 창 재배열 비용)는 이 산술로 알 수 없다. 논문에도 지연 측정은 없다.

실행: python3 analysis/window_attn.py   (결과: analysis/window_results.json)
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "window_results.json"
R = {}

D, M, DEPTH, FULL = 1280, 3420, 32, 4  # 7B ViT (Hub config). 72B는 M=3456
WIN = 4  # 병합 격자 기준 창 변 (= 112 / 2 / 14)


def smart_resize(h, w, factor=28, min_pixels=3136, max_pixels=12845056):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def window_sq_sum(gh, gw):
    """병합 격자 gh x gw(= 패치 2gh x 2gw)에서 창별 패치 수 제곱의 합과 창 수."""
    tot, nwin = 0, 0
    for i in range(0, gh, WIN):
        for j in range(0, gw, WIN):
            hh, ww = min(WIN, gh - i), min(WIN, gw - j)
            n = 4 * hh * ww
            tot += n * n
            nwin += 1
    return tot, nwin


def vit_flops(h_px, w_px, d=D, m=M, depth=DEPTH, full=FULL, windowed=True):
    gh, gw = h_px // 28, w_px // 28
    N = 4 * gh * gw
    lin = 2 * N * (4 * d * d + 3 * d * m)
    attn_full = 4 * d * N * N
    ws, nwin = window_sq_sum(gh, gw)
    attn_win = 4 * d * ws
    if windowed:
        att = full * attn_full + (depth - full) * attn_win
    else:
        att = depth * attn_full
    lin_tot = depth * lin
    merger = 2 * (N // 4) * ((4 * d) * (4 * d) + (4 * d) * 3584)
    return {"N_patches": N, "llm_tokens": N // 4, "linear": lin_tot, "attn": att, "total": lin_tot + att, "merger": merger,
            "attn_full_layer": attn_full, "attn_win_layer": attn_win, "n_windows": nwin}


def llm_prefill_flops(n_tok, h=3584, I=18944, L=28, nh=28, nkv=4):
    hd = h // nh
    per_tok = 2 * (h * h + 2 * h * nkv * hd + h * h + 3 * h * I)
    attn = 2 * n_tok * n_tok * h  # 인과 마스크 평균: 4 n^2 h / 2
    return L * (n_tok * per_tok + attn)


SIZES = [(224, 224), (448, 448), (672, 672), (1080, 1920), (1440, 2560), (2160, 3840), (2880, 5120), (3508, 2480), (7016, 4960)]
R["rows"] = []
for h, w in SIZES:
    hb, wb = smart_resize(h, w)
    a = vit_flops(hb, wb, windowed=True)
    b = vit_flops(hb, wb, windowed=False)
    llm = llm_prefill_flops(a["llm_tokens"])
    R["rows"].append({
        "orig": [h, w], "resized": [hb, wb], "N_patches": a["N_patches"], "llm_tokens": a["llm_tokens"],
        "vit_gflops_window": a["total"] / 1e9, "vit_gflops_allfull": b["total"] / 1e9, "ratio_allfull_over_window": b["total"] / a["total"],
        "attn_share_window": a["attn"] / a["total"], "attn_share_allfull": b["attn"] / b["total"],
        "full_layers_share_of_vit": FULL * a["attn_full_layer"] / a["total"],
        "llm7b_prefill_gflops": llm / 1e9, "vit_over_llm": a["total"] / llm,
        "n_windows": a["n_windows"],
    })

# 선형성 점검: 큰 N에서 로그-로그 기울기. 창 층만이면 기울기 1, 전체 층 4개가 섞이면 2로 향함.
Ns = [4 * k * k for k in (8, 16, 32, 64, 96, 128)]  # 정사각 입력, 병합 격자 k x k
pts = []
for k in (8, 16, 32, 64, 96, 128):
    f = vit_flops(28 * k, 28 * k)
    pts.append((f["N_patches"], f["total"], f["attn"]))
slopes = []
for (n1, t1, _), (n2, t2, _) in zip(pts, pts[1:]):
    slopes.append(math.log(t2 / t1) / math.log(n2 / n1))
R["loglog_slope_total"] = {"N": [p[0] for p in pts], "slopes": slopes}

# 교차점: 전체 어텐션 4층의 어텐션 FLOPs가 ViT 나머지 전부(선형 32층 + 창 어텐션 28층)와 같아지는 N (정사각 가정, 연속 근사)
lo, hi = 64, 10 ** 6
for _ in range(60):
    mid = (lo + hi) / 2
    k = math.sqrt(mid / 4)
    f = vit_flops(int(28 * round(k)), int(28 * round(k)))
    if FULL * f["attn_full_layer"] < f["total"] - FULL * f["attn_full_layer"]:
        lo = mid
    else:
        hi = mid
R["crossover_N_patches"] = {"N": lo, "llm_tokens": lo / 4, "as_fraction_of_max_16384_tokens": lo / 4 / 16384}

# 창 층 한 층의 어텐션 비용이 전체 층 대비 몇 배 싸진가 (정사각, N 패치): n_w^2 * (N / n_w) / N^2 = n_w / N
R["window_layer_attn_ratio"] = {str(n): 64 / n for n in (256, 1024, 4096, 16384, 65536)}

# 영상: 프레임 묶음마다 끊기므로 격자 수에 선형. 2 fps 60초 448x448 영상의 ViT FLOPs
f = vit_flops(448, 448)
grids = 60
R["video_example"] = {"clip": "60 s, 2 fps, 448x448", "grids": grids, "vit_tflops": grids * f["total"] / 1e12,
                      "per_grid_gflops": f["total"] / 1e9, "llm_tokens": grids * f["llm_tokens"]}
# 논문 상한(영상 토큰 24,576, 프레임 768)에서 ViT FLOPs: 384 격자 x 64토큰(224x224)
f2 = vit_flops(224, 224)
R["video_at_cap"] = {"grids": 384, "tokens_per_grid": f2["llm_tokens"], "vit_tflops": 384 * f2["total"] / 1e12,
                     "llm7b_prefill_tflops": llm_prefill_flops(384 * f2["llm_tokens"]) / 1e12}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
for r in R["rows"]:
    print(r["orig"], r["resized"], r["llm_tokens"], "ViT window %.1f G, allfull %.1f G, x%.2f, attn share %.2f -> %.2f, full4 share %.2f, vit/llm %.3f" % (
        r["vit_gflops_window"], r["vit_gflops_allfull"], r["ratio_allfull_over_window"], r["attn_share_allfull"], r["attn_share_window"], r["full_layers_share_of_vit"], r["vit_over_llm"]))
print("slopes", [round(s, 3) for s in slopes])
print("crossover", R["crossover_N_patches"])
print(R["video_example"], R["video_at_cap"])
