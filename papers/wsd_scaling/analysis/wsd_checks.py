"""Hägele 외(2024, arXiv:2405.18392) 검증 계산. numpy와 scipy만 쓴다. 신경망 학습은 없다.

part
  sched   식 (1)과 (1-sqrt), 냉각 모양별 평균 학습률, 코사인과 WSD의 학습률 적분 (닫힌 식과 수열 합)
  flops   부록 A.3의 FLOPs 함수, 표 1·2의 파라미터 수·토큰 수·토큰/파라미터 비, 모델별 절감 비율, 그림 13a 총합
  chin    그림 13b의 Chinchilla 5.59e23 대 2.36e23 (Chinchilla 표 A9의 50개 모델)
  figs    논문 PDF의 벡터 그림에서 값을 읽는다 (그림 3 오른쪽, 5, 13a, 23). pdftocairo 필요
  stats   그림 23의 24개 (모델, 길이) 쌍으로 코사인 대 냉각 대 SWA 비교, 토큰 환산, 그림 12의 직선
  bench   표 4·5 재계산과 이항 표준오차, 동등성 판정
  all     위를 모두

실행: 저장소 루트에서 python wsd_scaling/analysis/wsd_checks.py <part>   (각각 수 초, 메모리 100 MB 안팎)
입력: wsd_scaling/paper/paper.pdf (arXiv 2405.18392v3). 결과: analysis/wsd_checks_results.json
"""
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
SCRATCH = os.path.join(HERE, "..", ".scratch")
RESULTS = os.path.join(HERE, "wsd_checks_results.json")


def save(part, obj):
    cur = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    cur[part] = obj
    json.dump(cur, open(RESULTS, "w"), indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ 학습률 일정 (식 1, 1-sqrt)
def wsd_lr(n, N, N_warm, N_decay, shape="sqrt", peak=1.0):
    """식 (1). 워밍업은 선형 증가(논문 본문 식에는 이 가지가 n/N_warm으로 적혀야 하나 추출본에는 상수로 보임)."""
    n = np.asarray(n, float)
    x = np.clip((n - (N - N_decay)) / N_decay, 0, 1)
    f = {"linear": 1 - x, "sqrt": 1 - np.sqrt(x), "square": 1 - x ** 2,
         "cos": 0.5 * (1 + np.cos(np.pi * x)), "mirror_cos": 1 - 0.5 * (1 + np.cos(np.pi * (1 - x)))}[shape]
    lr = np.where(n < N_warm, n / N_warm, np.where(n <= N - N_decay, 1.0, f))
    return peak * lr


def cos_lr(n, N, N_warm, final=0.1, peak=1.0):
    n = np.asarray(n, float)
    t = np.clip((n - N_warm) / (N - N_warm), 0, 1)
    dec = final + (1 - final) * 0.5 * (1 + np.cos(np.pi * t))
    return peak * np.where(n < N_warm, n / N_warm, dec)


def part_sched():
    out = {}
    # 냉각 구간 평균 학습률: 1-x^a의 평균은 a/(a+1)
    out["cooldown_mean_lr_closed"] = {
        "linear(a=1)": 0.5, "1-sqrt(a=0.5)": 1 / 3, "1-x^0.3": 0.3 / 1.3, "1-x^0.2": 0.2 / 1.2, "1-x^0.1": 0.1 / 1.1,
        "1-square": 2 / 3, "cos(냉각 구간에만)": 0.5, "mirror_cos": 0.5}
    N, Nw, Nd = 100000, 300, 20000
    nn = np.arange(1, N + 1)
    num = {}
    for sh in ("linear", "sqrt", "square", "cos", "mirror_cos"):
        lr = wsd_lr(nn, N, Nw, Nd, sh)
        num[sh] = float(lr[N - Nd:].mean())
    out["cooldown_mean_lr_numeric(Nd=20000)"] = num
    # 1-x^a, a<0.5 (그림 18)
    out["cooldown_mean_lr_exponent"] = {str(a): a / (a + 1) for a in (0.1, 0.2, 0.3, 0.4, 0.5, 1.0)}
    # 반감 시점: 1-x^a = 1/2 -> x = 0.5^(1/a)
    out["cooldown_fraction_until_lr_half"] = {"linear": 0.5, "1-sqrt": 0.5 ** 2, "1-x^0.3": 0.5 ** (1 / 0.3)}
    # 냉각 처음 1%의 학습률 하락: 1-sqrt는 기울기가 -inf
    out["lr_after_1pct_of_cooldown"] = {"linear": 0.99, "1-sqrt": 1 - math.sqrt(0.01)}
    # 코사인(10%까지)과 WSD(20% 냉각)의 학습률 총합. 표 2는 WSD 최대 학습률을 코사인의 절반으로 둔다.
    rows = {}
    for (name, N_, Nw_) in (("33M 10k", 10000, 300), ("124M 25k", 25000, 300), ("210M 50k", 50000, 300)):
        n_ = np.arange(1, N_ + 1)
        c = cos_lr(n_, N_, Nw_, 0.1, peak=2.0).sum()     # 코사인 최대 2e-3 (단위 1e-3)
        lin = wsd_lr(n_, N_, Nw_, int(0.2 * N_), "linear", peak=1.0).sum()
        sq = wsd_lr(n_, N_, Nw_, int(0.2 * N_), "sqrt", peak=1.0).sum()
        rows[name] = {"cosine_peak2": float(c), "wsd_linear_peak1": float(lin), "wsd_sqrt_peak1": float(sq),
                      "ratio_linear": float(lin / c), "ratio_sqrt": float(sq / c)}
    out["lr_integral_cosine_vs_wsd_halfpeak"] = rows
    # 같은 최대 학습률(1)로 비교하면
    n_ = np.arange(1, 25001)
    out["lr_integral_same_peak_124M_25k"] = {
        "cosine": float(cos_lr(n_, 25000, 300, 0.1).sum()),
        "wsd_linear": float(wsd_lr(n_, 25000, 300, 5000, "linear").sum()),
        "wsd_sqrt": float(wsd_lr(n_, 25000, 300, 5000, "sqrt").sum())}
    # 이음매 연속성
    out["continuity"] = {"f_at_start": float(wsd_lr(N - Nd, N, Nw, Nd, "sqrt")), "f_at_end": float(wsd_lr(N, N, Nw, Nd, "sqrt"))}
    save("sched", out)
    return out


# ------------------------------------------------------------------ FLOPs (부록 A.3 그림 14 / flops.ipynb)
def flops_paper(n_layers, seq_len, vocab_size, d_model, key_size, num_heads, ffw_size, swiglu=True):
    """그림 14의 함수. 순전파 FLOPs에 3을 곱한다(역전파 2배 가정)."""
    emb = 2 * seq_len * vocab_size * d_model
    attn = (2 * 3 * seq_len * d_model * key_size * num_heads + 2 * seq_len * seq_len * key_size * num_heads
            + 3 * num_heads * seq_len * seq_len + 2 * seq_len * seq_len * key_size * num_heads
            + 2 * seq_len * key_size * num_heads * d_model)
    dense = 2 * seq_len * ((3 if swiglu else 2) * d_model * ffw_size)
    logits = 2 * seq_len * d_model * vocab_size
    return 3 * (emb + n_layers * (attn + dense) + logits)


def params_nb(vocab, n_layers, d_model, key_size, heads, ffw, swiglu=True):
    """flops.ipynb의 parameter_count: 임베딩은 한 번만 센다."""
    attn = 4 * d_model * heads * key_size
    return vocab * d_model + n_layers * (attn + (3 if swiglu else 2) * d_model * ffw)


# 표 1 (d_model, n_layers, ffw, heads), 표 2 (학습률 코사인/상수, 배치 토큰 수 단위 시퀀스, 스텝, 표의 비)
TABLE1 = {"33M": (384, 8, 1024, 6), "53M": (512, 8, 1536, 8), "60M": (512, 10, 1536, 8), "93M": (640, 12, 1792, 10),
          "124M": (768, 12, 2048, 12), "151M": (768, 16, 2048, 12), "210M": (768, 24, 2048, 12), "360M": (1024, 24, 2816, 16)}
TABLE2 = {"33M": (200, [3000, 7000, 10000], [9.2, 21.4, 30.6]),
          "53M": (200, [3750, 7500, 11250], [7.2, 14.5, 21.7]),
          "60M": (200, [7500, 12500, 17500], [12.8, 21.4, 30.0]),
          "93M": (200, [10000, 17500, 25000], [11.0, 19.2, 27.5]),
          "124M": (200, [15000, 25000, 35000], [12.4, 20.7, 29.0]),
          "151M": (200, [25000, 37500, 50000], [16.9, 25.3, 33.7]),
          "210M": (200, [37500, 50000, 62500], [18.4, 24.6, 30.7]),
          "360M": (400, [25000, 37500, 50000], [14.2, 21.3, 28.5])}  # 표 2는 0.2M 토큰 = 배치 400 x 512
VOCAB = 50257  # flops.ipynb. 본문 A.1은 50304(패딩된 GPT-2 어휘)라고 적는다


def part_flops():
    out = {"models": {}, "vocab_note": "notebook 50257, 본문 A.1 50304"}
    tot_cos = tot_cd = tot_cos_bug = tot_cd_bug = 0.0
    for name, (d, L, ffw, H) in TABLE1.items():
        bs, steps, ratios = TABLE2[name]
        P = params_nb(VOCAB, L, d, 64, H, ffw)
        fl = flops_paper(L, 512, VOCAB, d, 64, H, ffw) / 512          # 토큰당 FLOPs
        toks = [bs * 512 * s for s in steps]
        r = [t / P for t in toks]
        fls = [fl * t for t in toks]
        # 노트북의 절감 공식: (가장 긴 실행 + 0.2 x 나머지 합) / 전체 합
        sav = (fls[-1] + 0.2 * sum(fls[:-1])) / sum(fls)
        fl_bug = [fl * 200 * 512 * s for s in steps]                   # 360M 셀은 토큰에 400, FLOPs에 200을 쓴다
        sav_bug = (fl_bug[-1] + 0.2 * sum(fl_bug[:-1])) / sum(fl_bug)
        tot_cos += sum(fls); tot_cd += fls[-1] + 0.2 * sum(fls[:-1])
        tot_cos_bug += sum(fl_bug); tot_cd_bug += fl_bug[-1] + 0.2 * sum(fl_bug[:-1])
        out["models"][name] = {
            "params_M": P / 1e6, "flops_per_token": fl, "flops_per_token_over_6N": fl / (6 * P),
            "tokens_B": [t / 1e9 for t in toks], "ratio_ours": [round(x, 1) for x in r], "ratio_table2": ratios,
            "ratio_match": all(abs(a - b) <= 0.15 for a, b in zip(r, ratios)),
            "cosine_total_flops": sum(fls), "cooldown_total_flops": fls[-1] + 0.2 * sum(fls[:-1]),
            "saving_fraction_cost": sav, "saving_fraction_cost_with_notebook_bug": sav_bug}
    out["total_cosine"] = tot_cos
    out["total_cooldown"] = tot_cd
    out["total_cost_ratio"] = tot_cd / tot_cos
    out["total_cosine_with_360M_bug"] = tot_cos_bug
    out["total_cooldown_with_360M_bug"] = tot_cd_bug
    out["total_cost_ratio_with_bug"] = tot_cd_bug / tot_cos_bug
    # 길이 비 10:20:30에서 20% 냉각의 이론 비율
    out["theory_ratio_10_20_30_cool20"] = (30 + 0.2 * 30) / 60
    # 그림 13a의 냉각 막대가 식과 어긋나므로 다른 회계 (긴 상수 실행을 끝까지 + 세 냉각 전부)를 시험한다
    t2c = t2d = 0.0
    for name, (d, L, ffw, H) in TABLE1.items():
        bs, steps, _ = TABLE2[name]
        fl = flops_paper(L, 512, VOCAB, d, 64, H, ffw) / 512
        fls = [fl * bs * 512 * s_ for s_ in steps]
        t2c += sum(fls)
        t2d += fls[-1] + 0.2 * sum(fls)      # 최장 길이 + 세 냉각(최장 포함)
    out["alt_accounting_full_const_run_plus_all_cooldowns"] = {"cost_ratio": t2d / t2c, "cooldown_total": t2d}
    # 길이 k개, 냉각 f일 때: (max + f * 나머지 합) / 합
    out["theory_k_runs"] = {f"k={k},f=0.2": (k + 0.2 * sum(range(1, k))) / sum(range(1, k + 1)) for k in (2, 3, 4, 6, 10)}
    # 표 3의 1B 모델 (d 1792, 24층, ffw 4864, 14헤드 x 128, 어휘 49152, 임베딩 공유)
    P1 = params_nb(49152, 24, 1792, 128, 14, 4864)
    out["table3_1B"] = {"params_M": P1 / 1e6, "tokens_per_param_100B": 100e9 / P1, "tokens_per_param_460B": 460e9 / P1,
                        "tokens_55k_x_1.8M": 55e3 * 1.8e6, "tokens_220k_x_2M": 220e3 * 2e6, "tokens_220k_x_2097152": 220e3 * 2097152,
                        "flops_per_token_over_6N": flops_paper(24, 2048, 49152, 1792, 128, 14, 4864) / 2048 / (6 * P1)}
    save("flops", out)
    return out


# Chinchilla 표 A9의 50개 모델 (Mparam, d_model, ffw_size, kv_size, n_heads, n_layers). Hoffmann 외(2022) 부록 J에서 옮김
CHIN_A9 = [
    (44, 512, 2048, 64, 8, 8), (57, 576, 2304, 64, 9, 9), (74, 640, 2560, 64, 10, 10), (90, 640, 2560, 64, 10, 13), (106, 640, 2560, 64, 10, 16),
    (117, 768, 3072, 64, 12, 12), (140, 768, 3072, 64, 12, 15), (163, 768, 3072, 64, 12, 18), (175, 896, 3584, 64, 14, 14), (196, 896, 3584, 64, 14, 16),
    (217, 896, 3584, 64, 14, 18), (251, 1024, 4096, 64, 16, 16), (278, 1024, 4096, 64, 16, 18), (306, 1024, 4096, 64, 16, 20), (425, 1280, 5120, 128, 10, 18),
    (489, 1280, 5120, 128, 10, 21), (509, 1408, 5632, 128, 11, 18), (552, 1280, 5120, 128, 10, 24), (587, 1408, 5632, 128, 11, 21), (632, 1536, 6144, 128, 12, 19),
    (664, 1408, 5632, 128, 11, 24), (724, 1536, 6144, 128, 12, 22), (816, 1536, 6144, 128, 12, 25), (893, 1792, 7168, 128, 14, 20), (1018, 1792, 7168, 128, 14, 23),
    (1143, 1792, 7168, 128, 14, 26), (1266, 2048, 8192, 128, 16, 22), (1424, 2176, 8704, 128, 17, 22), (1429, 2048, 8192, 128, 16, 25), (1593, 2048, 8192, 128, 16, 28),
    (1609, 2176, 8704, 128, 17, 25), (1731, 2304, 9216, 128, 18, 24), (1794, 2176, 8704, 128, 17, 28), (2007, 2304, 9216, 128, 18, 28), (2283, 2304, 9216, 128, 18, 32),
    (2298, 2560, 10240, 128, 20, 26), (2639, 2560, 10240, 128, 20, 30), (2980, 2560, 10240, 128, 20, 34), (3530, 2688, 10752, 128, 22, 36), (3802, 2816, 11264, 128, 22, 36),
    (4084, 2944, 11776, 128, 22, 36), (4516, 3072, 12288, 128, 24, 36), (6796, 3584, 14336, 128, 28, 40), (9293, 4096, 16384, 128, 32, 42), (11452, 4352, 17408, 128, 32, 47),
    (12295, 4608, 18432, 128, 36, 44), (12569, 4608, 18432, 128, 32, 47), (13735, 4864, 19456, 128, 32, 47), (14940, 4992, 19968, 128, 32, 49), (16183, 5120, 20480, 128, 40, 47),
]


def part_chin():
    rows = CHIN_A9
    out = {"n_models": len(rows), "variants": {}}
    for vocab in (32000, 50257):
        for swiglu in (False, True):
            tot_c = tot_cd = tot_6nd = 0.0
            for (Mp, d, ffw, kv, H, L) in rows:
                N = Mp * 1e6
                fl_tok = flops_paper(L, 1024, vocab, d, kv, H, ffw, swiglu) / 1024
                for M in (10, 15, 20, 25):
                    tot_c += fl_tok * M * N
                    tot_6nd += 6 * N * M * N
                tot_cd += fl_tok * N * (25 + 0.1 * (10 + 15 + 20))
            out["variants"][f"vocab{vocab}_swiglu{swiglu}"] = {"cosine": tot_c, "cooldown": tot_cd, "ratio": tot_cd / tot_c,
                                                               "sixND_cosine": tot_6nd}
    out["paper"] = {"cosine": 5.59e23, "cooldown": 2.36e23, "ratio": 2.36 / 5.59}
    out["theory_ratio"] = (25 + 0.1 * 45) / 70
    # 같은 모델 집합의 6ND 합 (M=10..25)
    save("chin", out)
    return out


# ------------------------------------------------------------------ PDF 벡터 그림 읽기
def run_svg(page):
    os.makedirs(SCRATCH, exist_ok=True)
    f = os.path.join(SCRATCH, f"pg{page}.svg")
    if not os.path.exists(f):
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), PDF, f], check=True)
    return open(f).read()


def paths(svg):
    out = []
    for m in re.finditer(r"<path ([^>]*)/>", svg):
        a = m.group(1)
        d = re.search(r' d="([^"]*)"', a)
        if not d:
            continue
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", d.group(1))]
        pts = list(zip(nums[0::2], nums[1::2]))
        tr = re.search(r'transform="matrix\(([^)]*)\)"', a)
        if tr:
            sx, _, _, sy, tx, ty = [float(x) for x in tr.group(1).split(",")]
            pts = [(sx * x + tx, sy * y + ty) for x, y in pts]
        f = re.search(r'fill="rgb\(([^)]*)\)"', a)
        s = re.search(r'stroke="rgb\(([^)]*)\)"', a)
        out.append({"pts": pts, "fill": f.group(1) if f else None, "stroke": s.group(1) if s else None})
    return out


def lin(v, v0, y0, v1, y1):
    return v0 + (v - y0) * (v1 - v0) / (y1 - y0)


def part_figs():
    out = {}
    # ---- 그림 23 (쪽 22): 8개 크기 x 3개 길이 x 4개 방법의 막대. 눈금 0 -> 411.176, 10 -> 391.039 (pt)
    P = paths(run_svg(22))
    cmap = {"65.09": "cosine", "12.94": "cooldown", "32.54": "swa_cosine", "94.90": "swa_const"}
    bars = []
    for p in P:
        if p["fill"] and p["fill"][:5] in cmap and len(p["pts"]) <= 5:
            ys = [q[1] for q in p["pts"]]; xs = [q[0] for q in p["pts"]]
            if abs(max(ys) - 411.176) < 0.3 and 140 < min(xs) < 700:
                bars.append((min(xs), cmap[p["fill"][:5]], (411.176 - min(ys)) / (411.176 - 391.039) * 10))
    bars.sort()
    assert len(bars) == 96, len(bars)
    sizes = list(TABLE1)
    f23 = {}
    for gi, name in enumerate(sizes):
        g = bars[gi * 12:(gi + 1) * 12]
        d = {"cosine": [], "cooldown": [], "swa_cosine": [], "swa_const": []}
        for i, (_, m, v) in enumerate(g):
            d[m].append(round(v, 2))
        f23[name] = d
    out["fig23_final_ppl"] = f23
    # ---- 그림 13a (쪽 9): 총 FLOPs 눈금 0 -> 312.36, 5e19 -> 289.34, 1e20 -> 266.32. GPU 시간 0 -> 312.36, 100 -> 293.31
    P9 = paths(run_svg(9))
    b13 = []
    for p in P9:
        if p["fill"] and p["fill"][:5] in ("65.09", "12.94") and len(p["pts"]) <= 5:
            xs = [q[0] for q in p["pts"]]; ys = [q[1] for q in p["pts"]]
            if (max(xs) - min(xs)) > 20 and abs(max(ys) - 312.36) < 0.3:
                b13.append((min(xs), p["fill"][:5], 312.36 - min(ys)))
    b13.sort()
    out["fig13a_bar_heights_pt"] = b13
    h = {(round(x), c): v for x, c, v in b13}
    vals = [v for _, _, v in b13]
    flops_cos, flops_cd = vals[0] / 23.02 * 5e19, vals[1] / 23.02 * 5e19
    gpu_cos, gpu_cd = vals[2] / 19.05 * 100, vals[3] / 19.05 * 100
    out["fig13a"] = {"flops_cosine": flops_cos, "flops_cooldown": flops_cd, "flops_ratio": flops_cd / flops_cos,
                     "gpuh_cosine": gpu_cos, "gpuh_cooldown": gpu_cd, "gpuh_ratio": gpu_cd / gpu_cos}
    # ---- 그림 3 오른쪽, 5 (쪽 4, 5)
    P4 = paths(run_svg(4))
    lrs = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3]
    names = {"96.07": "cos22k", "84.70": "cos33k", "44.31": "cos44k", "56.86": "cool22k", "21.96": "cool33k", "8.235": "cool44k"}
    f3 = {}
    for p in P4:
        if p["stroke"] and len(p["pts"]) == 5 and p["fill"] is None:
            k = [n for key, n in names.items() if p["stroke"].startswith(key)]
            xs = [q[0] for q in p["pts"]]
            if k and min(xs) > 330 and 338 < min(xs) < 340:
                pts = sorted(p["pts"])
                f3[k[0]] = [round(lin(y, 18, 162.1, 24, 90.9), 2) for _, y in pts]
    out["fig3_right_ppl_by_lr"] = {"lr": lrs, **f3}
    P5 = paths(run_svg(5))
    cols = {"56.86": "a", "33.72": "b", "15.42": "c", "8.235": "d"}
    f5l = {"15k": None, "25k": None, "35k": None, "50k": None}
    series, dashed = [], []
    for p in P5:
        if p["stroke"] and p["fill"] is None:
            xs = [q[0] for q in p["pts"]]; ys = [q[1] for q in p["pts"]]
            if len(p["pts"]) == 7 and max(xs) < 300:
                series.append(("left", p))
            elif len(p["pts"]) == 2 and ys[0] == ys[1] and abs(min(xs) - 161.3) < 0.5 and abs(max(xs) - 299.9) < 0.5 and p["stroke"] != "100%, 100%, 100%" and p["stroke"] != "0%, 0%, 0%":
                dashed.append(("left", p))
            elif len(p["pts"]) == 7 and min(xs) > 330:
                series.append(("right", p))
            elif len(p["pts"]) == 2 and ys[0] == ys[1] and abs(min(xs) - 332.5) < 0.5 and abs(max(xs) - 471.9) < 0.5 and p["stroke"] not in ("100%, 100%, 100%", "0%, 0%, 0%"):
                dashed.append(("right", p))
    left_n = ["15k", "25k", "35k", "50k"]
    right_n = ["lr0.0005", "lr0.001", "lr0.002"]
    f5 = {"left": {}, "right": {}}
    for side, names_, x0, perx, ytk in (("left", left_n, 167.6, 140.0, (19, 167.9, 24, 85.3)), ("right", right_n, 338.9, 140.75, (19, 169.4, 24, 86.3))):
        ss = [p for s, p in series if s == side]
        dd = [p for s, p in dashed if s == side]
        ss.sort(key=lambda p: -sum(q[1] for q in p["pts"]))   # 아래(손실 큼)부터: 정렬 후 이름 붙이기는 색 밝기로
        for nm, p in zip(names_, sorted(ss, key=lambda p: -float(p["stroke"].split("%")[0]))):
            pts = sorted(p["pts"])
            f5[side][nm] = {"frac": [round((x - x0) / perx, 2) for x, _ in pts], "ppl": [round(lin(y, ytk[0], ytk[1], ytk[2], ytk[3]), 2) for _, y in pts]}
        for nm, p in zip(names_, sorted(dd, key=lambda p: -float(p["stroke"].split("%")[0]))):
            f5[side][nm]["cosine"] = round(lin(p["pts"][0][1], ytk[0], ytk[1], ytk[2], ytk[3]), 2)
    out["fig5"] = f5

    # ---- 그림 4 오른쪽(200k 스텝, 20% 냉각)과 그림 6 오른쪽(5% 냉각)의 마지막 점. 눈금 16 -> 321.7, 18 -> 299.7 (pt)
    def ppl_y(y):
        return 16 + (321.7 - y) * 2 / 22.0

    def last_of(P_, stroke_prefix, xmin, xmax_min):
        best = None
        for p in P_:
            if p["stroke"] and p["stroke"].startswith(stroke_prefix) and p["fill"] is None and len(p["pts"]) > 40:
                xs = [q[0] for q in p["pts"]]
                if min(xs) > xmin and max(xs) > xmax_min:
                    pt = max(p["pts"])
                    if best is None or pt[0] > best[0]:
                        best = pt
        return best
    ends = {}
    for fig, P_, xmin, xmax_min in (("fig4_right_200k_20pct", P4, 300, 455), ("fig6_right_200k_5pct", P5, 300, 425)):
        e = {}
        for nm, pre in (("cosine", "44.31"), ("linear", "8.235"), ("sqrt", "92.93")):
            pt = last_of(P_, pre, xmin, xmax_min if nm != "sqrt" or fig.startswith("fig4") else 360)
            e[nm] = None if pt is None else round(ppl_y(pt[1]), 2)
        ends[fig] = e
    out["end_points"] = ends
    save("figs", out)
    return out


# ------------------------------------------------------------------ 통계
def part_stats():
    figs = json.load(open(RESULTS))["figs"]
    f23 = figs["fig23_final_ppl"]
    sizes = list(TABLE1)
    tok = {n: [TABLE2[n][0] * 512 * s for s in TABLE2[n][1]] for n in sizes}
    P = {n: params_nb(VOCAB, TABLE1[n][1], TABLE1[n][0], 64, TABLE1[n][3], TABLE1[n][2]) for n in sizes}
    cos = np.array([v for n in sizes for v in f23[n]["cosine"]])
    cool = np.array([v for n in sizes for v in f23[n]["cooldown"]])
    swac = np.array([v for n in sizes for v in f23[n]["swa_cosine"]])
    swak = np.array([v for n in sizes for v in f23[n]["swa_const"]])
    out = {"n_pairs": int(len(cos))}

    def paired(a, b, label):
        d = a - b
        t = stats.ttest_rel(a, b)
        w = stats.wilcoxon(d)
        n = len(d)
        se = d.std(ddof=1) / math.sqrt(n)
        h = stats.t.ppf(0.975, n - 1) * se
        rel = np.log(a) - np.log(b)
        return {"label": label, "mean_diff_ppl": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)],
                "median_diff": float(np.median(d)), "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()),
                "max_abs_diff": float(np.abs(d).max()), "mean_rel_diff_pct": float(100 * (np.exp(rel.mean()) - 1)),
                "t_p": float(t.pvalue), "wilcoxon_p": float(w.pvalue),
                "sd_diff": float(d.std(ddof=1))}

    out["cosine_minus_cooldown"] = paired(cos, cool, "cosine - cooldown (양수이면 냉각이 낫다)")
    out["cosine_minus_swa_cosine"] = paired(cos, swac, "cosine - SWA(cosine)")
    out["cooldown_minus_swa_const"] = paired(swak, cool, "SWA(const) - cooldown (양수이면 냉각이 낫다)")
    out["cosine_minus_swa_const"] = paired(cos, swak, "cosine - SWA(const)")
    # 길이별
    byrun = {}
    for r in range(3):
        a = np.array([f23[n]["cosine"][r] for n in sizes]); b = np.array([f23[n]["cooldown"][r] for n in sizes])
        byrun[f"run{r + 1}"] = {"mean_diff": float((a - b).mean()), "n_pos": int((a > b).sum()), "n_neg": int((a < b).sum())}
    out["by_length_cosine_minus_cooldown"] = byrun
    # 크기별 추세
    sz = np.array([P[n] for n in sizes for _ in range(3)])
    rho = stats.spearmanr(np.log(sz), cos - cool)
    out["diff_vs_logN_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    ratio = np.array([tok[n][r] / P[n] for n in sizes for r in range(3)])
    rho2 = stats.spearmanr(ratio, cos - cool)
    out["diff_vs_tokens_per_param_spearman"] = {"rho": float(rho2.statistic), "p": float(rho2.pvalue)}
    # 토큰 환산: 같은 모델의 코사인 3개 길이에서 ln ppl 대 ln D 기울기
    slopes = {}
    for n in sizes:
        x = np.log(tok[n]); y = np.log(f23[n]["cosine"])
        slopes[n] = float(np.polyfit(x, y, 1)[0])
    out["cosine_dlnppl_dlnD"] = slopes
    s_all = np.array([slopes[n] for n in sizes for _ in range(3)])
    # ln(cos/cool) = |s| x dlnD  -> 냉각이 코사인보다 dlnD만큼 더 많은 토큰과 같다
    dln = (np.log(cos) - np.log(cool)) / (-s_all)
    out["token_equivalent_gain_pct"] = {"mean": float(100 * (np.exp(dln.mean()) - 1)), "min": float(100 * (np.exp(dln.min()) - 1)),
                                        "max": float(100 * (np.exp(dln.max()) - 1))}
    out["token_equivalent_gain_by_pair_pct"] = [round(float(100 * (math.exp(v) - 1)), 1) for v in dln]
    # 그림 12 오른쪽의 직선 y = 0.99x + 0.23 (y 코사인, x 냉각)
    sl, ic, r, p_, se = stats.linregress(cool, cos)
    out["fig12_fit_cos_on_cooldown"] = {"slope": float(sl), "intercept": float(ic), "r2": float(r ** 2), "slope_se": float(se),
                                        "paper": "y=0.99x+0.23", "x_range": [float(cool.min()), float(cool.max())]}
    sl2, ic2, r2_, _, se2 = stats.linregress(swak, cos)
    out["fig12_fit_cos_on_swaconst"] = {"slope": float(sl2), "intercept": float(ic2), "paper": "y=0.99x-0.30"}
    # 방법별 평균 ppl
    out["mean_ppl"] = {"cosine": float(cos.mean()), "cooldown": float(cool.mean()), "swa_cosine": float(swac.mean()), "swa_const": float(swak.mean())}
    # 시드와 반복이 없으므로 동등성 판정에는 시드 분산을 외부에서 가져와야 한다: 쌍 차이의 SD로 90% 신뢰구간 = TOST
    d = cos - cool
    n = len(d); se = d.std(ddof=1) / math.sqrt(n); h90 = stats.t.ppf(0.95, n - 1) * se
    out["tost_90ci_mean_diff"] = [float(d.mean() - h90), float(d.mean() + h90)]
    # 그림 3 오른쪽, 5의 읽은 값에서 비교
    f3 = figs["fig3_right_ppl_by_lr"]
    r3 = {}
    for L in ("22k", "33k", "44k"):
        c = np.array(f3["cos" + L]); k = np.array(f3["cool" + L])
        r3[L] = {"cosine_by_lr": c.tolist(), "cooldown_by_lr": k.tolist(), "best_cosine": float(c.min()), "best_cooldown": float(k.min()),
                 "best_diff": float(c.min() - k.min()), "argmin_cosine_lr": float(f3["lr"][int(c.argmin())]),
                 "argmin_cooldown_lr": float(f3["lr"][int(k.argmin())]),
                 "range_over_lr_cosine": float(c.max() - c.min()), "range_over_lr_cooldown": float(k.max() - k.min()),
                 "diff_at_each_lr": (c - k).round(2).tolist()}
    out["fig3_right"] = r3
    # 길이가 늘어도 손실이 줄지 않는 (모델, 방법) 조합
    nm = []
    for n in sizes:
        for m in ("cosine", "cooldown", "swa_cosine", "swa_const"):
            v = f23[n][m]
            if not (v[0] > v[1] > v[2]):
                nm.append({"size": n, "method": m, "ppl": v})
    out["non_monotone_in_length"] = nm
    keep = [i for i, n in enumerate(sizes) for _ in range(3)]
    mask = np.array([not (n == "360M") for n in sizes for _ in range(3)])
    d = (swak - cool)[mask]
    out["swa_const_minus_cooldown_without_360M"] = {"n": int(mask.sum()), "mean": float(d.mean()), "n_pos": int((d > 0).sum())}
    save("stats", out)
    return out


# ------------------------------------------------------------------ 표 4, 5
T4 = {"cols": ["Cosine to 10%", "Cosine to 0", "1-Sqrt 20%", "Linear 20%"],
      "rows": {"Aggregated Score": [46.26, 45.88, 46.23, 46.20], "MMLU": [30.21, 30.70, 30.84, 30.71], "ARC": [41.25, 42.35, 41.80, 41.25],
               "OpenBookQA": [35.40, 33.80, 36.00, 35.80], "PIQA": [76.10, 75.50, 76.50, 77.00], "HellaSwag": [56.30, 55.60, 55.80, 55.90],
               "CommonSenseQA": [36.10, 36.20, 37.00, 36.70], "SIQA": [40.70, 40.20, 39.60, 39.50], "Winogrande": [54.00, 52.70, 52.30, 52.70]}}
T5 = {"cols": ["Cosine to 0", "1-Sqrt 5%", "Linear 5%", "Linear 10%", "Linear 20%"],
      "rows": {"Aggregated Score": [48.03, 47.91, 47.84, 47.98, 47.92], "MMLU": [31.25, 31.71, 31.65, 31.78, 31.84], "ARC": [45.20, 44.10, 44.05, 44.15, 45.05],
               "OpenBookQA": [37.60, 37.80, 38.00, 38.20, 37.20], "PIQA": [78.10, 77.40, 77.40, 77.30, 77.80], "HellaSwag": [59.90, 59.60, 59.50, 60.00, 59.20],
               "CommonSenseQA": [37.70, 37.30, 36.70, 36.90, 36.90], "SIQA": [39.90, 39.50, 39.40, 39.50, 39.70], "Winogrande": [54.60, 55.90, 56.00, 56.00, 55.70]}}
# 값의 소수 자리로 추정한 문항 수. OBQA는 0.2 단위(500문항), 나머지는 0.1 단위(1000문항). ARC는 두 하위 과제 평균이라 0.05 단위.
N_ITEMS = {"MMLU": 1000, "ARC": 1000, "OpenBookQA": 500, "PIQA": 1000, "HellaSwag": 1000, "CommonSenseQA": 1000, "SIQA": 1000, "Winogrande": 1000}


def part_bench():
    out = {}
    for tname, T in (("table4", T4), ("table5", T5)):
        rows = T["rows"]
        names = [k for k in rows if k != "Aggregated Score"]
        arr = np.array([rows[k] for k in names])               # 8 x ncols
        agg_re = arr.mean(0)
        agg_err = np.abs(agg_re - np.array(rows["Aggregated Score"]))
        # 과제별 이항 표준오차, 집계 = 8과제 평균의 표준오차 (과제 독립)
        n_it = np.array([N_ITEMS[k] for k in names])
        se_task = np.sqrt((arr / 100) * (1 - arr / 100) / n_it[:, None]) * 100   # 열별
        se_agg = np.sqrt((se_task ** 2).sum(0)) / len(names)
        # 두 방법 차이의 표준오차 (독립 가정은 상한. 같은 문항 짝이면 더 작다)
        ncol = arr.shape[1]
        res = {"cols": T["cols"], "agg_recomputed": agg_re.round(3).tolist(), "agg_reported": rows["Aggregated Score"],
               "agg_max_abs_err": float(agg_err.max()), "se_agg_per_col": se_agg.round(3).tolist(),
               "pairs": {}}
        for i in range(ncol):
            for j in range(i + 1, ncol):
                dd = agg_re[i] - agg_re[j]
                se = math.sqrt(se_agg[i] ** 2 + se_agg[j] ** 2)
                per = {k: float((arr[a, i] - arr[a, j]) / math.sqrt(se_task[a, i] ** 2 + se_task[a, j] ** 2)) for a, k in enumerate(names)}
                res["pairs"][f"{T['cols'][i]} vs {T['cols'][j]}"] = {
                    "agg_diff": float(dd), "se_diff_unpaired": float(se), "z": float(dd / se), "p": float(2 * (1 - stats.norm.cdf(abs(dd / se)))),
                    "tost_equiv_margin_90": float(1.645 * se), "max_abs_task_z": float(max(abs(v) for v in per.values()))}
        # 최대 격차
        out[tname] = res
    # 100B 대 460B 집계 (코사인 to 10%와 코사인 to 0은 서로 다른 기준선이다)
    out["agg_100B_vs_460B_to0"] = {"100B_cos0": 45.88, "460B_cos0": 48.03, "diff": 48.03 - 45.88}
    # 문항 수 추정 근거: 값이 0.2의 배수인지
    out["granularity_obqa_multiple_of_0.2"] = all(abs(v / 0.2 - round(v / 0.2)) < 1e-6 for v in T4["rows"]["OpenBookQA"] + T5["rows"]["OpenBookQA"])
    out["granularity_piqa_multiple_of_0.1"] = all(abs(v / 0.1 - round(v / 0.1)) < 1e-6 for v in T4["rows"]["PIQA"] + T5["rows"]["PIQA"])
    save("bench", out)
    return out


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    parts = {"sched": part_sched, "flops": part_flops, "chin": part_chin, "figs": part_figs, "stats": part_stats, "bench": part_bench}
    for k in (parts if part == "all" else [part]):
        t = parts[k]()
        print(k, "done")
