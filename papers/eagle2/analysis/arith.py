"""Eagle 2 파라미터·토큰·계산량·GPU 시간 산술 검산 (모델 실행 없음).

상수는 공개 HF 모델의 config.json(nvidia/Eagle2-1B, 2B, 9B)과 논문 표 4, 표 A에서 옮겼다.
출력: arith_results.json
"""
import json
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arith_results.json")

# Qwen2.5 계열 LLM (config.json 값). 어휘 151674는 Eagle2 HF config의 값.
LLM = {
    "Eagle2-1B": dict(h=896, ffn=4864, L=24, heads=14, kv=2, vocab=151674, tied=True),
    "Eagle2-2B": dict(h=1536, ffn=8960, L=28, heads=12, kv=2, vocab=151674, tied=True),
    "Eagle2-9B": dict(h=3584, ffn=18944, L=28, heads=28, kv=4, vocab=151674, tied=False),
}
# SigLIP-So400m (patch 14, 448): config.json
SIGLIP = dict(h=1152, ffn=4304, L=27, patch=14, img=448)
CONVNEXT_HIDDEN = 3072          # convnext_encoder.py: hidden_size 3072 (ConvNeXt-XXLarge)
CONVNEXT_PARAMS_APPROX = 0.847e9  # open_clip convnext_xxlarge 비전 탑 공개 규모(근사, 이 스크립트가 계산하지 않음)
PAPER_TABLE4 = {"Eagle2-1B": {"connector_M": 4.9, "full_B": 0.9},
                "Eagle2-2B": {"connector_M": 9.4, "full_B": 2.0},
                "Eagle2-9B": {"connector_M": 40.0, "full_B": 8.9}}
PAPER_GPU = {"stage1": (128, 2.5), "stage1.5": (256, 28), "stage2": (256, 6)}  # (H100 수, 시간), 표 A


def llm_params(c):
    hd = c["h"] // c["heads"]
    kvd = c["kv"] * hd
    attn = c["h"] * c["h"] + c["h"] + 2 * (c["h"] * kvd + kvd) + c["h"] * c["h"]  # q(+bias), k,v(+bias), o
    mlp = 3 * c["h"] * c["ffn"]
    norm = 2 * c["h"]
    per = attn + mlp + norm
    body = c["L"] * per + c["h"]
    emb = c["vocab"] * c["h"]
    total = body + emb + (0 if c["tied"] else emb)
    return {"per_layer": per, "non_embedding": body, "embedding": emb, "total": total}


def siglip_params(s):
    per = 4 * s["h"] * s["h"] + 4 * s["h"] + 2 * s["h"] * s["ffn"] + s["ffn"] + s["h"] + 4 * s["h"]
    tokens = (s["img"] // s["patch"]) ** 2
    emb = 3 * s["patch"] ** 2 * s["h"] + s["h"] + tokens * s["h"]
    return {"layers": s["L"] * per, "embeddings": emb, "total": s["L"] * per + emb + 2 * s["h"], "tokens": tokens}


def connector_params(llm_h, in_dim):
    # LayerNorm(in) + Linear(in->h) + GELU + Linear(h->h)  (modeling_eagle_chat.py mlp1)
    return 2 * in_dim + in_dim * llm_h + llm_h + llm_h * llm_h + llm_h


def siglip_flops(s, tiles):
    tokens = (s["img"] // s["patch"]) ** 2
    per_layer_mm = 2 * tokens * (4 * s["h"] ** 2 + 2 * s["h"] * s["ffn"])
    attn = 4 * tokens * tokens * s["h"]
    return tiles * s["L"] * (per_layer_mm + attn)


def llm_prefill_flops(c, T):
    p = llm_params(c)["non_embedding"]
    attn = 4 * c["L"] * c["h"] * T * T / 2  # 인과 마스크 절반
    return 2 * p * T + attn


def closest_v1(ar, ratios, w, h, size):
    """eaglevl/train/dataset.py find_closest_aspect_ratio (비율만 봄, InternVL 방식)을 다시 쓴 것."""
    best, best_diff = (1, 1), float("inf")
    area = w * h
    for r in ratios:
        diff = abs(ar - r[0] / r[1])
        if diff < best_diff:
            best_diff, best = diff, r
        elif diff == best_diff and area > 0.5 * size * size * r[0] * r[1]:
            best = r
    return best


def closest_v2(ar, ratios, w, h, size):
    """find_closest_aspect_ratio_v2 / HF demo.py 판(비율과 면적을 함께 봄)을 다시 쓴 것."""
    best, best_f = (1, 1), float("-inf")
    area = w * h
    for r in ratios:
        t = r[0] / r[1]
        f = min(r[0] * r[1] * size * size / area, 0.6) * min(t / ar, ar / t)
        if f > best_f:
            best_f, best = f, r
    return best


def tokens_for(w, h, max_tiles=12, size=448, rule="v2", thumbnail=True):
    ratios = sorted(dyn_grids(max_tiles), key=lambda x: x[0] * x[1])
    ar = w / h
    g = (closest_v2 if rule == "v2" else closest_v1)(ar, ratios, w, h, size)
    tiles = g[0] * g[1]
    n = tiles + (1 if thumbnail and tiles != 1 else 0)
    return {"grid": g, "tiles": tiles, "forward_tiles": n, "tokens": n * 256}


def dyn_grids(max_tiles):
    return sorted({(i, j) for i in range(1, max_tiles + 1) for j in range(1, max_tiles + 1) if i * j <= max_tiles})


def main():
    res = {}
    sg = siglip_params(SIGLIP)
    res["siglip"] = sg
    models = {}
    for name, c in LLM.items():
        lp = llm_params(c)
        in_dim = (CONVNEXT_HIDDEN + SIGLIP["h"] * 4) if name == "Eagle2-9B" else SIGLIP["h"] * 4
        cp = connector_params(c["h"], in_dim)
        total = lp["total"] + sg["total"] + cp + (CONVNEXT_PARAMS_APPROX if name == "Eagle2-9B" else 0)
        models[name] = {
            "llm_total_B": round(lp["total"] / 1e9, 3), "llm_non_embedding_B": round(lp["non_embedding"] / 1e9, 3),
            "connector_in_dim": in_dim, "connector_M": round(cp / 1e6, 2),
            "paper_connector_M": PAPER_TABLE4[name]["connector_M"],
            "total_B_calc": round(total / 1e9, 3), "paper_full_B": PAPER_TABLE4[name]["full_B"],
        }
    res["models"] = models

    # 토큰 수: 논문 표 4 식 (i*j+1)*256 대 코드(use_thumbnail은 타일이 2개 이상일 때만)
    grids = dyn_grids(12)
    res["n_grids_max12"] = len(grids)
    res["tokens_per_tile"] = (SIGLIP["img"] // SIGLIP["patch"] // 2) ** 2
    res["convnext_tokens_per_tile"] = (512 // 32) ** 2
    res["tokens_formula"] = {"max_tiles_12": (12 + 1) * 256, "single_tile_paper_formula": (1 * 1 + 1) * 256,
                             "single_tile_code": 256, "2x1_tiles": (2 + 1) * 256}

    # 대표 해상도의 타일·토큰 수: 비율만 보는 규칙(v1) 대 비율+면적 규칙(v2, 공개 코드)
    sizes = {"640x480": (640, 480), "1024x768": (1024, 768), "1920x1080": (1920, 1080),
             "2480x3508(A4 300dpi)": (2480, 3508), "800x2400(긴 스크린샷)": (800, 2400),
             "4000x3000": (4000, 3000), "448x448": (448, 448), "336x336": (336, 336)}
    res["tokens_by_image"] = {k: {"v1": tokens_for(w, h, rule="v1"), "v2": tokens_for(w, h, rule="v2")}
                              for k, (w, h) in sizes.items()}

    # 계산량: 타일 수별 SigLIP 비전 인코더와 LLM prefill(텍스트 토큰 100개 가정)
    TXT = 100
    rows = []
    for tiles in (1, 3, 7, 13):
        img_tokens = 256 if tiles == 1 else tiles * 256
        entry = {"tiles_forward": tiles, "image_tokens": img_tokens}
        sf = siglip_flops(SIGLIP, tiles)
        entry["siglip_TFLOPs"] = round(sf / 1e12, 3)
        for name, c in LLM.items():
            lf = llm_prefill_flops(c, img_tokens + TXT)
            entry[name] = {"llm_prefill_TFLOPs": round(lf / 1e12, 3),
                           "siglip_share_of_siglip_plus_llm": round(sf / (sf + lf), 3)}
        rows.append(entry)
    res["flops"] = rows
    res["flops_note"] = "ConvNeXt-XXL(9B만 사용)의 FLOPs는 계산하지 않았다. 9B의 비전 비중은 아래 값보다 크다."

    # 표 A: GPU 시간
    gpu = {k: v[0] * v[1] for k, v in PAPER_GPU.items()}
    res["gpu_hours"] = {**gpu, "total": sum(gpu.values())}

    # 표 4: 단계별 학습 표본 수, 배치, 최대 길이에서 대략의 스텝 수
    S = {"stage1": (1.2e6, 1024), "stage1.5": (21.6e6, 1024), "stage2": (4.6e6, 256)}
    res["steps_per_epoch"] = {k: round(n / b) for k, (n, b) in S.items()}
    # 패킹을 쓰면 샘플이 묶이므로 배치 크기 단위가 샘플인지 팩인지는 논문에 없다(참고만).
    res["samples_per_gpu_hour_stage1.5"] = round(21.6e6 / gpu["stage1.5"])
    res["samples_per_gpu_hour_stage2"] = round(4.6e6 / gpu["stage2"])
    # 표 2의 표본 수 합: 표 5 단계2 추가량 합 = 표 6 12.7M
    res["t5_stage2_sum_M"] = round(5.2 + 0.8 + 2.0 + 0.7 + 0.5 + 0.2 + 2.3 + 1.0, 2)

    # 표 6 한 줄 한 줄을 다시 만드는 데 드는 H100 시간의 대략값(가정: 시간은 표본 수에 비례, 표 A의 처리량 사용).
    # 단계2 실행: 12.7, 8.2, 8.2, 4.6, 4.6, 4.6, 4.6(MoVE) M 표본. 단계1.5 실행: 처음, 재갱신, MoVE 3회.
    s2_samples = [12.7, 8.2, 8.2, 4.6, 4.6, 4.6, 4.6]
    s2_hours = sum(s2_samples) * 1e6 / res["samples_per_gpu_hour_stage2"]
    s15_hours = 3 * gpu["stage1.5"]
    res["t6_cost_estimate_h100_hours"] = {"stage2_runs": round(s2_hours), "stage1.5_runs": round(s15_hours),
                                          "total": round(s2_hours + s15_hours),
                                          "note": "하한에 가까운 추정. 실패한 실행, 단계1, 표 5의 8개 실행은 포함하지 않음"}

    # 패킹 알고리즘(그림 10) 대 단순 탐욕: 고정된 작은 배열에서 성질만 확인
    lengths = [7000, 6500, 6000, 1200, 1000, 900, 800, 700, 600, 500, 400, 300]
    L = 8192
    res["packing_demo"] = packing_demo(lengths, L)

    with open(OUT, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", OUT)


def naive_greedy(lengths, L):
    """LLaMA-Factory식: 정렬 없이 현재 팩에 들어가면 넣고, 안 들어가면 새 팩(first-fit 계열)."""
    packs = [[]]
    for x in lengths:
        if sum(packs[-1]) + x <= L:
            packs[-1].append(x)
        else:
            packs.append([x])
    return packs


def balanced_greedy(lengths, L):
    """논문 그림 10: 내림차순 정렬 후 가장 덜 찬 팩에 넣고, 안 들어가면 빈 팩을 추가."""
    s = sorted(lengths, reverse=True)
    n0 = (sum(s) + L - 1) // L
    packs = [[] for _ in range(n0)]
    tot = [0] * n0
    k = 0
    i = 0
    while i < len(s):
        x = s[i]
        if tot[k] + x <= L:
            packs[k].append(x)
            tot[k] += x
            i += 1
        else:
            packs.append([])
            tot.append(0)
        k = tot.index(min(tot))
    return packs


def packing_demo(lengths, L):
    # 오름차순 입력(데이터가 길이순으로 들어오는 최악)과 원래 순서 둘 다 본다.
    out = {}
    for tag, seq in (("as_given", lengths), ("ascending", sorted(lengths))):
        n = naive_greedy(seq, L)
        b = balanced_greedy(seq, L)
        out[tag] = {
            "naive_packs": [sum(p) for p in n], "naive_counts": [len(p) for p in n],
            "balanced_packs": [sum(p) for p in b], "balanced_counts": [len(p) for p in b],
            "naive_n": len(n), "balanced_n": len(b),
            "naive_max_minus_min": max(sum(p) for p in n) - min(sum(p) for p in n),
            "balanced_max_minus_min": max(sum(p) for p in b) - min(sum(p) for p in b),
        }
    out["lengths"] = lengths
    out["L"] = L
    out["total"] = sum(lengths)
    out["min_packs"] = math.ceil(sum(lengths) / L)
    return out


if __name__ == "__main__":
    main()
