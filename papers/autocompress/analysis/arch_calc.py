#!/usr/bin/env python3
"""하이브리드(Mamba-2, MoE, 어텐션) 구성의 파라미터·캐시·메모리 계산기와 논문 구조 검산. 표준 라이브러리만 씁니다.

입력: 공개 모델 config의 숫자(아래 CFG에 옮겨 둠), fig13_vs_bolt.json
  - fig13_vs_bolt.json: 논문 그림 13의 점 40+40개를 PDF 벡터 좌표(PyMuPDF get_drawings)에서 읽은 값과
    공개 체크포인트 config의 block_configs 값. 읽는 코드는 extract_fig13()에 있음(paper/paper.pdf 필요).
출력: arch_calc_results.json
절: A 파라미터 검산(Lightning, Super, 공개 74B), B 그림 13 대 공개 74B 층별 대조,
    C 사례 연구 메모리(W + C), D 5080 작업량 캐시, E 같은 파라미터에서 깊이 대 폭 지연 대리 지표(그림 4 직선 기반)
"""
import json, os, math

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "arch_calc_results.json")
R = {}

# 공개 config(2026-12-06, huggingface.co/nvidia/...)에서 옮긴 값
CFG = {
    "lightning": dict(h=2688, V=131072, nm=23, nmoe=23, nattn=6, mh=64, mhd=64, G=8, N=128, conv=4,
                      nq=32, nkv=2, ahd=128, E=128, F=1856, S=3712, topk=6, latent=None),
    "super": dict(h=4096, V=131072, nm=40, nmoe=40, nattn=8, mh=128, mhd=64, G=8, N=128, conv=4,
                  nq=32, nkv=2, ahd=128, E=512, F=2688, S=5376, topk=22, latent=1024),
}


def mamba_params(c, H=None):
    H = H or c["mh"]
    di = H * c["mhd"]
    return c["h"] * (2 * di + 2 * c["G"] * c["N"] + H) + (di + 2 * c["G"] * c["N"]) * c["conv"] + di * c["h"] + 3 * H + di + c["h"]


def attn_params(c):
    return c["h"] * c["nq"] * c["ahd"] * 2 + c["h"] * c["nkv"] * c["ahd"] * 2 + c["h"]


def moe_params(c, E, F, S=None, topk=None):
    S = c["S"] if S is None else S
    d = c["latent"] or c["h"]
    router = c["h"] * E
    experts = E * 2 * d * F
    shared = 2 * c["h"] * S
    lat = 2 * c["h"] * c["latent"] if c["latent"] else 0
    total = router + experts + shared + lat + c["h"]
    k = topk if topk is not None else c["topk"]
    active = router + k * 2 * d * F + shared + lat + c["h"]
    return total, active


def model_params(c, moe_list=None):
    """moe_list: [(E, F)]*nmoe. 없으면 부모 값."""
    moe_list = moe_list or [(c["E"], c["F"])] * c["nmoe"]
    tot = act = 0
    for E, F in moe_list:
        t, a = moe_params(c, E, F)
        tot += t; act += a
    base = c["nm"] * mamba_params(c) + c["nattn"] * attn_params(c) + 2 * c["V"] * c["h"] + c["h"]
    return tot + base, act + base


def extract_fig13(pdf="../paper/paper.pdf"):
    """논문 21쪽(그림 13)의 벡터 점을 읽어 (전문가 수 40개, MoE 폭 40개)를 돌려준다. PyMuPDF 필요.
    파랑 점 = 전문가 수(눈금선 240..496, 간격 64), 주황 점 = MoE 폭(1536, 2048, 2304, 2560). 점의 y 좌표를 눈금선으로 환산한다."""
    import pymupdf
    page = pymupdf.open(os.path.join(HERE, pdf))[20]
    dr = page.get_drawings()

    def pts(rgb):
        out = []
        for x in dr:
            c = x.get("fill")
            if c and abs(c[0] - rgb[0]) < .01 and abs(c[2] - rgb[2]) < .01 and x["rect"].width < 5:
                r = x["rect"]
                out.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        return sorted(out)

    a, b = pts((0.1647, 0.4706, 0.8392)), pts((0.922, 0.408, 0.204))
    ke = (199.559 - 189.274) / 64          # 눈금선 y 240 -> 199.559, 304 -> 189.274
    kw = (286.785 - 267.207) / 512         # 눈금선 y 1536 -> 286.785, 2048 -> 267.207
    return [round(240 + (199.559 - y) / ke) for _, y in a], [round(1536 + (286.785 - y) / kw) for _, y in b]


if __name__ == "__main__" and "--extract" in __import__("sys").argv:
    e, w = extract_fig13()
    fv0 = json.load(open(os.path.join(HERE, "fig13_vs_bolt.json")))
    print("재추출 일치:", e == fv0["fig13_experts"], w == fv0["fig13_widths"])
    raise SystemExit

# ---------------------------------------------------------------- A
A = {}
for name, paper in (("lightning", (31.6, 3.6)), ("super", (120.0, 12.0))):
    c = CFG[name]
    t, a = model_params(c)
    A[name] = {"total_B": round(t / 1e9, 2), "active_B": round(a / 1e9, 2), "reference_total_B": paper[0], "reference_active_B": paper[1]}

fv = json.load(open(os.path.join(HERE, "fig13_vs_bolt.json")))
bolt = list(zip(fv["bolt_experts"], fv["bolt_widths"]))
c = dict(CFG["super"])
t, _ = model_params(c, bolt)
# 공개 74B는 top-k 9
c9 = dict(c, topk=9)
tb = sum(moe_params(c9, E, F)[0] for E, F in bolt)
ab = sum(moe_params(c9, E, F)[1] for E, F in bolt)
base = c["nm"] * mamba_params(c) + c["nattn"] * attn_params(c) + 2 * c["V"] * c["h"] + c["h"]
A["bolt_74B_public"] = {"total_B": round((tb + base) / 1e9, 2), "active_B_top9": round((ab + base) / 1e9, 2),
                       "reference_total_B": 74, "reference_active_B": 9, "reduction_vs_parent_pct": round((1 - (tb + base) / model_params(CFG["super"])[0]) * 100, 1)}
R["A_param_check"] = A

# ---------------------------------------------------------------- B
B = {"experts_match": sum(x == y for x, y in zip(fv["fig13_experts"], fv["bolt_experts"])),
     "widths_match": sum(x == y for x, y in zip(fv["fig13_widths"], fv["bolt_widths"])), "n_moe_layers": len(fv["bolt_experts"]),
     "expert_values": sorted(set(fv["bolt_experts"])), "width_values": sorted(set(fv["bolt_widths"])),
     "uniform_baseline_same_total_params_note": "논문 부록 D: 전문가 240-496, 중간 크기 1536-2560, 부모 512와 2688"}
R["B_fig13_vs_public_checkpoint"] = B

# ---------------------------------------------------------------- C 사례 연구 메모리 (BF16, 배치 16, 문맥 131,072)
C = {}
Hm, hd, Gm, Nst = 128, 64, 8, 128
kv_tok = 8 * 2 * 2 * 128 * 2  # 어텐션 8층 x (K,V) x KV헤드 2 x head_dim 128 x BF16 2바이트
conv_state = (Hm * hd + 2 * Gm * Nst) * (4 - 1)  # 합성곱 상태 원소 수(층당)
ssm_state = Hm * hd * Nst  # SSM 상태 원소 수(층당), FP32
mamba_bytes_seq = 40 * (ssm_state * 4 + conv_state * 2)
ctx, batch = 131072, 16
GB = 1e9
for tag, params in (("AutoCompress_74B", tb + base), ("parent_120B", model_params(CFG["super"])[0])):
    W = params * 2
    Cc = batch * (ctx * kv_tok + mamba_bytes_seq)
    C[tag] = {"weights_GB": round(W / GB, 1), "kv_cache_GB": round(batch * ctx * kv_tok / GB, 1), "mamba_state_GB": round(batch * mamba_bytes_seq / GB, 2),
              "W_plus_C_GB": round((W + Cc) / GB, 1)}
C["kv_bytes_per_token"] = kv_tok
C["measured_GB_paper"] = 178
C["residual_P_R_eps_GB"] = round(178 - C["AutoCompress_74B"]["W_plus_C_GB"], 1)
C["parent_est_GB_paper"] = 280
C["parent_residual_GB"] = round(280 - C["parent_120B"]["W_plus_C_GB"], 1)
C["parent_weights_alone_GiB"] = round(model_params(CFG["super"])[0] * 2 / 2 ** 30, 1)
C["b200_capacity_GB_paper"] = 180
C["max_weights_if_cache_only_GB"] = round(180 - C["AutoCompress_74B"]["kv_cache_GB"] - C["AutoCompress_74B"]["mamba_state_GB"], 1)
C["note"] = "BF16 KV, FP32 SSM 상태, 합성곱 상태 BF16 가정. 논문은 서빙 정밀도를 사례 연구에서 BF16이라고만 씀"
R["C_case_study_memory"] = C

# ---------------------------------------------------------------- D 5080 작업량 (표 1, 부록 C)
cl = CFG["lightning"]
ctx5080 = 262144 + 16384 + 1024
kv_fp8 = cl["nattn"] * 2 * cl["nkv"] * cl["ahd"] * 1  # FP8
mamba_seq = cl["nm"] * ((cl["mh"] * cl["mhd"] * cl["N"]) * 4 + (cl["mh"] * cl["mhd"] + 2 * cl["G"] * cl["N"]) * 3 * 1)
D = {"tokens": ctx5080, "kv_bytes_per_token_fp8": kv_fp8, "kv_GiB": round(ctx5080 * kv_fp8 / 2 ** 30, 3),
     "mamba_state_MiB_per_seq": round(mamba_seq / 2 ** 20, 1),
     "kv_if_all_52_layers_were_attention_GiB": round(ctx5080 * 52 * 2 * cl["nkv"] * cl["ahd"] / 2 ** 30, 2),
     "memory_target_GiB": 13.96, "measured_ac_GiB": 13.61, "formula_ac_GiB_fig12": 9.36,
     "implied_weights_plus_other_GiB": round(13.61 - ctx5080 * kv_fp8 / 2 ** 30 - mamba_seq / 2 ** 30, 2)}
D["note"] = "5080 학생 구조(층별 폭)는 그림 10에 막대로만 있어 가중치를 따로 세지 않음. KV는 어텐션 6층만 문맥에 비례"
R["D_5080_cache"] = D

# ---------------------------------------------------------------- E 깊이 대 폭 대리 지표
# 그림 4 예시 행(hidden 1408)의 직선 계수: MoE 디코드 = 36.6 us + 0.00844 us x F, Mamba = 0.681 us x 헤드
# hidden이 다르면 h x F에 비례해 폭 항을 늘리는 것이 가정. 두 점으로 맞춘 값이라 순서와 크기 차례만 본다.
a_moe, b_moe, b_mamba, attn_dec, nonlayer = 36.6, 0.00844, 0.681, 213.5, 262.0


def proxy_decode_us(h, mamba_layers, moe_layers, F, attn_layers, heads=64):
    t = nonlayer
    t += mamba_layers * b_mamba * heads * (h / 1408)
    t += moe_layers * (a_moe + b_moe * F * (h / 1408))
    t += attn_layers * attn_dec
    return t


E = []
h = 1408
base_F, base_L = 1856, 23
tot_expert_units = base_F * base_L  # 라우팅 전문가 파라미터 총량에 비례(전문가 수 고정)
for L in (23, 16, 12, 8):
    F = round(tot_expert_units / L / 64) * 64
    params_rel = L * F / tot_expert_units
    E.append({"moe_layers": L, "F": F, "expert_params_rel": round(params_rel, 3),
              "proxy_decode_us": round(proxy_decode_us(h, 23, L, F, 6), 1)})
for r in E:
    r["proxy_rel_to_parent"] = round(r["proxy_decode_us"] / E[0]["proxy_decode_us"], 3)
R["E_depth_vs_width_proxy"] = {"rows": E, "coef": {"a_moe_us": a_moe, "b_moe_us_per_F": b_moe, "b_mamba_us_per_head": b_mamba},
                              "note": "Mamba 23층과 어텐션 6층은 고정, MoE 층 수만 줄이고 폭을 늘려 라우팅 전문가 파라미터를 같게 둠. 계수 출처는 논문 그림 4 예시 한 곳"}

json.dump(R, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT)
print(json.dumps(R, ensure_ascii=False, indent=1)[:5000])
