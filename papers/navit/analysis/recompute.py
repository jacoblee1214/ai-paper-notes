"""논문 인쇄 수치의 재계산(표 1, 2, 4, 5, 그림 4, 8, 10의 인쇄 값)과 패킹 효율 산술. 결과는 recompute_results.json.

표본 추출·학습·모델 추론 없음. 값은 모두 paper/paper.txt(arXiv v1)에서 옮겨 적은 것이다.
실행: python3 recompute.py  (torch, scipy 필요, 같은 폴더의 minimal_impl.py를 읽음)
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    first_fit_decreasing, greedy_pack, layer_flops, implied_keep_fraction, kept_count, mean_tokens_uniform_side,
    packing_attention_overhead, padding_fraction,
)

OUT = os.path.join(os.path.dirname(__file__), "recompute_results.json")

# ---------------------------------------------------------------- 표 2 (부록 A.1)
# (모델, 패치, TPU 열 값, 학습 스텝, 시퀀스 길이, 시퀀스당 이미지, 배치 이미지, 학습 이미지)
T2 = [
    ("ViT-B/32", 32, 1.4e11, 1.0e5, 49, 1.0, 4.0e3, 4.0e8), ("ViT-B/32", 32, 3.5e11, 2.5e5, 49, 1.0, 4.0e3, 1.0e9),
    ("ViT-B/32", 32, 7.1e11, 5.0e5, 49, 1.0, 4.0e3, 2.0e9), ("ViT-B/32", 32, 1.4e12, 1.0e6, 49, 1.0, 4.0e3, 4.0e9),
    ("ViT-B/16", 16, 4.7e11, 1.0e5, 196, 1.0, 4.0e3, 4.0e8), ("ViT-B/16", 16, 1.1e12, 2.5e5, 196, 1.0, 4.0e3, 1.0e9),
    ("ViT-B/16", 16, 2.3e12, 5.0e5, 196, 1.0, 4.0e3, 2.0e9), ("ViT-B/16", 16, 4.7e12, 1.0e6, 196, 1.0, 4.0e3, 4.0e9),
    ("ViT-L/16", 16, 9.8e11, 1.0e5, 196, 1.0, 4.0e3, 4.0e8), ("ViT-L/16", 16, 2.4e12, 2.5e5, 196, 1.0, 4.0e3, 1.0e9),
    ("ViT-L/16", 16, 4.9e12, 5.0e5, 196, 1.0, 4.0e3, 2.0e9), ("ViT-L/16", 16, 9.8e12, 1.0e6, 196, 1.0, 4.0e3, 4.0e9),
    ("NaViT-B/32", 32, 1.4e11, 9.8e4, 64, 5.41, 2.2e4, 2.1e9), ("NaViT-B/32", 32, 3.5e11, 2.4e5, 64, 5.41, 2.2e4, 5.3e9),
    ("NaViT-B/32", 32, 7.1e11, 4.8e5, 64, 5.41, 2.2e4, 1.0e10), ("NaViT-B/32", 32, 1.4e12, 9.7e5, 64, 5.41, 2.2e4, 2.1e10),
    ("NaViT-B/16", 16, 4.7e11, 9.3e4, 256, 4.87, 1.9e4, 1.8e9), ("NaViT-B/16", 16, 1.1e12, 2.3e5, 256, 4.88, 1.9e4, 4.6e9),
    ("NaViT-B/16", 16, 2.3e12, 4.6e5, 256, 4.88, 1.9e4, 9.2e9), ("NaViT-B/16", 16, 4.7e12, 9.2e5, 256, 4.88, 1.9e4, 1.8e10),
    ("NaViT-L/16", 16, 9.8e11, 9.7e4, 256, 4.88, 1.9e4, 1.9e9), ("NaViT-L/16", 16, 2.4e12, 2.4e5, 256, 4.87, 1.9e4, 4.8e9),
    ("NaViT-L/16", 16, 4.9e12, 4.8e5, 256, 4.87, 1.9e4, 9.6e9), ("NaViT-L/16", 16, 9.8e12, 9.6e5, 256, 4.88, 1.9e4, 1.9e10),
]


def table2():
    rows = []
    for name, p, tpu, steps, L, ips, bimg, timg in T2:
        seqs_per_batch = 4000  # ViT 행의 "Batch Images" 4.0e3에서 역산(ViT는 시퀀스 하나에 이미지 하나), 표에 시퀀스 수 열은 없다
        recomputed_images = steps * ips * seqs_per_batch
        rows.append({
            "name": name, "tpu_col": tpu, "steps": steps, "seq_len": L, "images_per_seq": ips,
            "table_batch_images": bimg, "table_train_images": timg,
            "recomputed_train_images_4000_seq": recomputed_images,
            "rel_diff_vs_table": recomputed_images / timg - 1,
            "tpu_col_per_step": tpu / steps,
        })
    # 같은 TPU 열 값끼리 짝지은 NaViT / ViT 이미지 수 비
    pairs = []
    for fam in ("B/32", "B/16", "L/16"):
        v = [r for r in rows if r["name"] == "ViT-" + fam]
        n = [r for r in rows if r["name"] == "NaViT-" + fam]
        for rv, rn in zip(v, n):
            pairs.append({
                "family": fam, "tpu_col_vit": rv["tpu_col"], "tpu_col_navit": rn["tpu_col"],
                "images_ratio_table": rn["table_train_images"] / rv["table_train_images"],
                "per_step_cost_ratio_navit_over_vit": rn["tpu_col_per_step"] / rv["tpu_col_per_step"],
                "token_ratio_per_sequence": rn["seq_len"] / rv["seq_len"],
            })
    # 이미지당 평균 패치 수와 역산 토큰 유지 비율(논문은 Table 2 실험의 버리기 비율을 적지 않았다)
    implied = []
    for fam, p, L, ips in (("B/32", 32, 64, 5.41), ("B/16", 16, 256, 4.88)):
        tpi = mean_tokens_uniform_side(64, 256, p)
        keep = implied_keep_fraction(L, ips, tpi)
        implied.append({
            "family": fam, "mean_tokens_per_image_no_drop": tpi,
            "images_per_seq_if_no_drop": L / tpi, "images_per_seq_table": ips,
            "implied_keep_fraction": keep, "implied_mean_drop_rate": 1 - keep,
            "implied_mean_drop_rate_if_2pct_padding": 1 - implied_keep_fraction(L * 0.98, ips, tpi),
        })
    fl = {c["family"]: c["per_step_flops_ratio_navit_over_vit_same_batch_seqs"]
          for c in table2_flops_check() if "per_step_flops_ratio_navit_over_vit_same_batch_seqs" in c}
    for pr in pairs:  # TPU 열이 아니라 층 FLOPs로 계산량을 맞췄다면 NaViT가 볼 수 있는 이미지 수 비(우리 추정)
        pr["images_ratio_if_flops_matched"] = pr["images_ratio_table"] * pr["per_step_cost_ratio_navit_over_vit"] / fl[pr["family"]]
    return rows, pairs, implied


def table2_flops_check():
    """ViT 행의 "TPU" 열 값이 학습 FLOPs(층 FLOPs x 층 수 x 3, 이미지 수 곱)에 비례하는지. 패치 임베딩·헤드는 뺀다."""
    cfg = {"B/32": (768, 12, 3072, 49), "B/16": (768, 12, 3072, 196), "L/16": (1024, 24, 4096, 196)}
    nav_tokens = {"B/32": 64, "B/16": 256, "L/16": 256}
    out = []
    for fam, (d, depth, m, n) in cfg.items():
        per_img = depth * layer_flops(n, d, m)["total"]
        rows = [r for r in T2 if r[0] == "ViT-" + fam]
        for name, p, tpu, steps, L, ips, bimg, timg in rows:
            train_flops = 3 * per_img * timg
            out.append({"family": fam, "tpu_col": tpu, "train_images": timg, "fwd_flops_per_image": per_img,
                        "train_flops_3x": train_flops, "flops_per_tpu_col_unit": train_flops / tpu})
        out.append({"family": fam, "per_step_flops_ratio_navit_over_vit_same_batch_seqs":
                    depth * layer_flops(nav_tokens[fam], d, m)["total"] / per_img})
    return out


# ---------------------------------------------------------------- 표 5 (부록 F): ImageNet / ImageNet-A / ObjectNet
# (전처리, 패밀리, 계산량, [ViT IN, NaViT IN, ViT A, NaViT A, ViT ON, NaViT ON])
T5 = [
    ("crop", "B/32", 1.4e11, 54.4, 63.5, 14.7, 32.7, 32.9, 41.2), ("crop", "B/32", 1.4e12, 65.5, 68.2, 30.7, 42.5, 44.2, 45.7),
    ("crop", "B/32", 3.6e11, 60.2, 65.6, 22.0, 37.0, 38.0, 43.5), ("crop", "B/32", 7.2e11, 63.7, 67.2, 26.6, 40.1, 41.7, 45.1),
    ("crop", "B/16", 1.2e12, 66.4, 68.5, 37.3, 52.3, 47.2, 48.4), ("crop", "B/16", 2.4e12, 68.7, 70.1, 43.5, 55.1, 50.5, 49.8),
    ("crop", "B/16", 4.8e11, 61.7, 66.0, 27.0, 44.2, 41.3, 45.9), ("crop", "B/16", 4.8e12, 70.3, 71.2, 48.8, 57.0, 52.8, 50.7),
    ("crop", "L/16", 2.5e12, 70.7, 73.6, 51.5, 65.5, 53.3, 55.0), ("crop", "L/16", 4.9e12, 73.0, 74.6, 57.6, 67.9, 56.2, 57.1),
    ("crop", "L/16", 9.9e11, 66.4, 71.1, 39.2, 58.6, 47.6, 52.1), ("crop", "L/16", 9.9e12, 73.9, 75.1, 60.4, 68.9, 57.7, 57.9),
    ("resize", "B/32", 1.4e11, 51.7, 64.0, 12.6, 26.7, 15.9, 31.6), ("resize", "B/32", 1.4e12, 63.6, 68.6, 22.8, 35.0, 25.3, 36.1),
    ("resize", "B/32", 3.6e11, 57.9, 66.2, 17.2, 30.1, 20.0, 33.8), ("resize", "B/32", 7.2e11, 61.6, 67.4, 20.7, 32.6, 23.5, 34.6),
    ("resize", "B/16", 1.2e12, 65.4, 69.2, 27.4, 43.9, 28.7, 38.7), ("resize", "B/16", 2.4e12, 67.7, 71.0, 32.5, 48.6, 32.0, 40.5),
    ("resize", "B/16", 4.8e11, 60.4, 66.5, 20.4, 36.8, 23.6, 35.3), ("resize", "B/16", 4.8e12, 69.5, 72.5, 36.2, 51.5, 34.2, 42.1),
    ("resize", "L/16", 2.5e12, 70.0, 73.9, 38.5, 59.9, 35.3, 45.6), ("resize", "L/16", 4.9e12, 72.3, 75.3, 44.3, 64.1, 38.8, 48.2),
    ("resize", "L/16", 9.9e11, 65.1, 71.5, 28.2, 51.6, 29.3, 41.5), ("resize", "L/16", 9.9e12, 73.2, 76.0, 47.3, 65.5, 39.8, 48.8),
]
# 평가 집합 크기: 논문 본문·부록에 없다. ImageNet val 50,000, ImageNet-A 7,500은 널리 알려진 크기(외부 지식),
# ObjectNet은 ImageNet과 겹치는 113개 클래스 이미지 수 18,574로 기억하나 미검증(가정). 단일 실행이라 시드 분산은 알 수 없다.
N_EVAL = {"imagenet": 50000, "imagenet_a": 7500, "objectnet": 18574}


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def table5():
    out = {"crop": [], "resize": []}
    summary = {}
    for kind in ("crop", "resize"):
        rows = [r for r in T5 if r[0] == kind]
        for r in rows:
            _, fam, comp, vin, nin, va, na, vo, no = r
            rec = {"family": fam, "compute": comp}
            for key, v, nv in (("imagenet", vin, nin), ("imagenet_a", va, na), ("objectnet", vo, no)):
                n = N_EVAL[key]
                d = nv - v
                # 독립 가정의 차이 표준오차(같은 문항을 보므로 짝지은 분산은 더 작을 것: 보수적)
                se = math.sqrt(v / 100 * (1 - v / 100) / n + nv / 100 * (1 - nv / 100) / n) * 100
                rec[key] = {"vit": v, "navit": nv, "diff": round(d, 1), "se_unpaired": round(se, 2),
                            "z_unpaired": round(d / se, 1)}
            out[kind].append(rec)
        for key in ("imagenet", "imagenet_a", "objectnet"):
            ds = [r[key]["diff"] for r in out[kind]]
            zs = [r[key]["z_unpaired"] for r in out[kind]]
            summary[f"{kind}/{key}"] = {
                "n_cells": len(ds), "navit_better": sum(d > 0 for d in ds), "vit_better_or_equal": sum(d <= 0 for d in ds),
                "min_diff": min(ds), "max_diff": max(ds), "mean_diff": round(sum(ds) / len(ds), 2),
                "cells_within_1.96se": sum(abs(z) < 1.96 for z in zs),
            }
    return out, summary


def fig14a():
    """그림 14(a)의 "p < 0.1" 인쇄 값(버리는 비율이 0.1 미만일 확률)을 부록 A.4의 Beta 모수로 다시 계산한다(scipy 필요).
    세 번째 패널의 최대 비율은 추출 텍스트에 없어 0.9로 가정했다(값이 맞아떨어지므로 그렇게 읽음)."""
    from scipy.stats import beta
    from minimal_impl import beta_params
    panels = ((0.4, [0.10, 0.25, 0.35], [60.3, 11.5, 1.3]), (0.7, [0.10, 0.25, 0.50, 0.65], [66.9, 27.3, 2.3, 0.1]),
              (0.9, [0.10, 0.25, 0.50, 0.70, 0.85], [70.4, 33.5, 5.9, 0.9, 0.1]))
    rows = []
    for dmax, mus, printed in panels:
        for mu, pr in zip(mus, printed):
            a, b = beta_params(mu, dmax)
            rows.append({"d_max": dmax, "d_mu": mu, "alpha": round(a, 4), "beta": round(b, 4),
                         "p_lt_0.1_recomputed_pct": round(100 * float(beta.cdf(0.1 / dmax, a, b)), 1), "printed_pct": pr})
    return {"rows": rows, "max_abs_diff_pct": max(abs(r["p_lt_0.1_recomputed_pct"] - r["printed_pct"]) for r in rows)}


# ---------------------------------------------------------------- 그림 4, 8, 10, 표 1, 4, 공정성 검정
def fig4():
    ds = [512, 1024, 2048, 4096, 6144]
    return {"n1": 256, "model_dims": ds,
            "closed_form_overhead": {str(k): [round(packing_attention_overhead(256, k, d), 4) for d in ds] for k in (1, 2, 4, 8)},
            "read_from_plot_8_packed_(approx)": {"1024": 0.28, "2048": 0.143, "4096": 0.072, "6144": 0.048},
            "note": "읽은 값은 300 dpi 확대 그림의 눈금 읽기(오차 약 +-1.5%p). 닫힌 식 n1 (k-1) / (6 d + n1)과 일치"}


def fig10a():
    # (이름, 평균 정확도 = 진한 막대, 최고 = 옅은 막대) 그림 10(a)의 인쇄 라벨(추출 텍스트에서 읽은 순서)
    rows = [("Learned 1D (ViT)", 53.8, 69.3), ("Learned 2D (Pix2struct)", 63.5, 71.3), ("Factorized abs (+)", 64.9, 71.5),
            ("Factorized abs (stack)", 64.8, 71.5), ("Factorized abs (x)", 64.2, 71.3), ("Sinusoidal abs", 64.4, 71.4),
            ("Fourier abs", 64.7, 71.3), ("Factorized frac (+)", 64.8, 71.4), ("Sinusoidal frac", 64.2, 71.5),
            ("Fourier frac", 63.9, 70.8)]
    fact = [r for r in rows if r[0].startswith(("Factorized", "Sinusoidal", "Fourier"))]
    avg = [r[1] for r in fact]
    best = [r[2] for r in fact]
    return {"rows": rows, "factorized_family_avg_range": [min(avg), max(avg)], "factorized_family_best_range": [min(best), max(best)],
            "learned2d_vs_best_factorized_avg_gap": round(max(avg) - 63.5, 1),
            "note": "열 순서(평균/최고)는 캡션에서 옮김, 추출 텍스트에서 읽어 오차 가능. 시드·구간 없음"}


def misc_tables():
    t1 = {"imagenet_zeroshot": (68.3, 72.9), "lvis_ap": (23.3, 28.3), "lvis_ap_rare": (17.2, 24.3)}
    t4 = {"seq_len": [128, 256, 384, 512, 640, 768, 1024], "ece": [0.047, 0.046, 0.048, 0.047, 0.047, 0.046, 0.045]}
    sched = {"fixed": 75.8, "decreasing_fast": 76.3, "decreasing_slow": 76.5, "increasing": 72.2}
    # 정확 부호순위 검정에서 달성 가능한 최소 양측 p = 2 / 2^n (동점 없음)
    min_n = {"p=3e-4": next(n for n in range(2, 40) if 2 / 2 ** n <= 3e-4), "p=0.02": next(n for n in range(2, 40) if 2 / 2 ** n <= 0.02)}
    return {
        "table1_diff": {k: {"vit": a, "navit": b, "abs": round(b - a, 1), "rel_pct": round(100 * (b / a - 1), 1)} for k, (a, b) in t1.items()},
        "table4": {**t4, "min": min(t4["ece"]), "max": max(t4["ece"]), "text_interval": [0.045, 0.047],
                   "text_interval_violated_by": [(s, e) for s, e in zip(t4["seq_len"], t4["ece"]) if not 0.045 <= e <= 0.047]},
        "fig8_schedule": {**sched, "gain_vs_fixed": {k: round(v - sched["fixed"], 1) for k, v in sched.items()}},
        "wilcoxon_min_pairs_for_reported_p": min_n,
    }


# ---------------------------------------------------------------- 패킹 효율 (결정적 목록)
def quantile_lengths(n_img, p, r_min=64, r_max=256, keep=None):
    """r ~ U(r_min, r_max)의 균등 분위수 r_i = r_min + (i + .5)/n (r_max - r_min), 이미지당 토큰 = round(r/p)^2.
    순서는 고정 치환 (i * 7919) mod n으로 섞는다. 난수를 쓰지 않는다."""
    xs = [r_min + (i + 0.5) / n_img * (r_max - r_min) for i in range(n_img)]
    toks = [max(1, round(x / p)) ** 2 for x in xs]
    if keep is not None:
        toks = [kept_count(t, 1 - keep) for t in toks]
    order = [(i * 7919) % n_img for i in range(n_img)]
    return [toks[i] for i in order]


def packing_demo():
    out = []
    for p, L, keep in ((16, 256, None), (16, 256, 0.47), (32, 64, None), (32, 64, 0.42)):
        lengths = quantile_lengths(2003, p, keep=keep)  # 2003: 소수라 치환이 전단사
        total = sum(lengths)
        nseq = math.ceil(total / L) + len(lengths)  # 넉넉히 열어 두고 쓴 시퀀스만 센다
        for name, fn in (("first_fit", greedy_pack), ("first_fit_decreasing", first_fit_decreasing)):
            assign, left = fn(lengths, L, nseq)
            used = [s for s in assign if s]
            # 마지막 시퀀스는 스트림 끝이라 덜 찼을 수 있으므로 앞의 시퀀스들의 패딩만 센다(first-fit는 앞에서부터 채움)
            body = used[:-1]
            out.append({
                "patch": p, "seq_len": L, "keep_fraction": keep, "algo": name, "n_images": len(lengths),
                "mean_tokens_per_image": round(total / len(lengths), 2), "n_sequences_used": len(used),
                "images_per_sequence": round(len(lengths) / len(used), 3), "leftover": len(left),
                "padding_fraction_all_used": round(padding_fraction(used, lengths, L), 4),
                "padding_fraction_excluding_last": round(padding_fraction(body, lengths, L), 4),
            })
    return out


def main():
    t2_rows, t2_pairs, t2_implied = table2()
    t5, t5_sum = table5()
    res = {
        "table2_rows": t2_rows, "table2_flops_check": table2_flops_check(), "table2_pairs": t2_pairs, "table2_implied_keep": t2_implied,
        "table5": t5, "table5_summary": t5_sum, "eval_set_sizes_assumed": N_EVAL,
        "fig4": fig4(), "fig14a": fig14a(), "fig10a": fig10a(), "misc": misc_tables(), "packing_demo": packing_demo(),
    }
    with open(OUT, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("wrote", OUT)
    print("T2 images ratio:", [round(p["images_ratio_table"], 2) for p in t2_pairs])
    print("T2 per-step cost ratio:", [round(p["per_step_cost_ratio_navit_over_vit"], 3) for p in t2_pairs])
    print("T2 recomputed images rel diff max:", max(abs(r["rel_diff_vs_table"]) for r in t2_rows))
    print("T2 implied keep:", [(d["family"], round(d["implied_keep_fraction"], 3), round(d["images_per_seq_if_no_drop"], 2)) for d in t2_implied])
    for k, v in t5_sum.items():
        print("T5", k, v)
    print("misc:", json.dumps(res["misc"], ensure_ascii=False))
    for r in res["packing_demo"]:
        print(r)


if __name__ == "__main__":
    main()
