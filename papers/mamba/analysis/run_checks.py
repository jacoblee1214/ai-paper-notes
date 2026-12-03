"""식 유도 검산(sympy), 수치 확인, 파라미터·FLOPs·메모리 산술. 결과는 results.json. CPU, 수 초. 학습 없음.
실행: python run_checks.py"""
import json
import math

import sympy as sp
import torch
import torch.nn.functional as F

import minimal_impl as mi

torch.set_num_threads(1)
R = {}

# ---------------------------------------------------------------------------------------------
# 1. sympy: ZOH 식 (4), 극한, Theorem 1
# ---------------------------------------------------------------------------------------------
dl, A, B, s, x = sp.symbols("Delta A B s x", real=True)
dpos = sp.Symbol("Delta", positive=True)
Aneg = sp.Symbol("A", negative=True)

# (i) ZOH는 입력이 구간에서 상수일 때 h' = A h + B x의 정확한 이산화
t, tau, h0, xx = sp.symbols("t tau h0 xx", real=True)
exact = sp.exp(Aneg * dpos) * h0 + sp.integrate(sp.exp(Aneg * (dpos - tau)) * B * xx, (tau, 0, dpos))
zoh = sp.exp(Aneg * dpos) * h0 + (sp.exp(Aneg * dpos) - 1) / Aneg * B * xx
R["zoh_exact_for_constant_input"] = sp.simplify(exact - zoh) == 0

# (ii) 급수와 극한
Bbar = (sp.exp(Aneg * dpos) - 1) / Aneg * B
R["Bbar_series_in_Delta"] = str(sp.series(Bbar, dpos, 0, 4).removeO())
R["Bbar_over_Delta_limit_0"] = str(sp.limit(Bbar / dpos, dpos, 0))  # B
R["Abar_limit_0"] = str(sp.limit(sp.exp(Aneg * dpos), dpos, 0))
R["Abar_limit_inf"] = str(sp.limit(sp.exp(Aneg * dpos), dpos, sp.oo))
R["Bbar_limit_inf"] = str(sp.limit(Bbar, dpos, sp.oo))  # -B/A
R["zoh_over_euler_B_ratio_series"] = str(sp.series(((sp.exp(Aneg * dpos) - 1) / Aneg / dpos), dpos, 0, 3).removeO())

# (iii) Theorem 1: N=1, A=-1, B=1, Delta = softplus(s)
D_ = sp.log(1 + sp.exp(s))
Abar = sp.exp(-D_)
Bbar1 = (sp.exp(-D_) - 1) / (-1) * 1
sigma = 1 / (1 + sp.exp(-s))
R["thm1_Abar_equals_1_minus_sigmoid"] = sp.simplify(Abar - (1 - sigma)) == 0
R["thm1_Bbar_equals_sigmoid"] = sp.simplify(Bbar1 - sigma) == 0

# (iii-b) 공식 코드의 B 이산화(Euler: b = Δ·B)로는 Theorem 1이 정확히 성립하지 않는다
R["thm1_euler_b_equals_softplus_not_sigmoid"] = {
    "b_euler(s=0)": float(sp.N(D_.subs(s, 0))), "b_zoh(s=0)": float(sp.N(sigma.subs(s, 0))),
    "max_abs(a+b-1)_euler_over_s_in_[-4,4]": max(abs(float(sp.N(Abar.subs(s, v) + D_.subs(s, v) - 1))) for v in range(-4, 5))}

# (iv) 일반화: B = -A이면 b = 1 - a (볼록 결합). Theorem 1은 A=-1, B=1의 특수한 경우
R["general_B_eq_minusA_gives_convex_combo"] = sp.simplify(((sp.exp(Aneg * dpos) - 1) / Aneg) * (-Aneg) - (1 - sp.exp(Aneg * dpos))) == 0

# (v) Δ·ΔA로 가는 a 의 '지수 안정성': A<0, Δ>0 -> 0 < a < 1 (항상 수축). 수치로도 확인
R["abar_in_unit_interval_numeric"] = bool(
    all(0 < math.exp(-d * k) < 1 for d in (1e-3, 1.0, 50.0) for k in (1, 2, 16)))

# ---------------------------------------------------------------------------------------------
# 2. 수치 확인(무작위 초기화 모듈, 학습 없음): 세 스캔의 최대 오차, float32 대 float64
# ---------------------------------------------------------------------------------------------
def make(dtype, Bsz=2, L=512, D=64, N=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, generator=g, dtype=torch.float64)
    A_ = -(torch.arange(1, N + 1, dtype=torch.float64).repeat(D, 1))
    args = (r(Bsz, L, D), F.softplus(r(Bsz, L, D) - 4.0), A_, r(Bsz, L, N), r(Bsz, L, N))  # Δ 중앙값 약 0.02(초기화 범위 근처)
    return tuple(a.to(dtype) for a in args)


ref = mi.scan_sequential(*make(torch.float64))[0]
scan_err = {}
for dt_name, dt in (("float64", torch.float64), ("float32", torch.float32)):
    a = make(dt)
    scale = ref.abs().max().item()
    for name, fn in (("sequential", mi.scan_sequential), ("associative", mi.scan_associative),
                     ("chunked16", lambda *z: mi.scan_chunked(*z, chunk=16)), ("chunked64", lambda *z: mi.scan_chunked(*z, chunk=64))):
        y = fn(*a)[0].double()
        scan_err[f"{dt_name}/{name}"] = {"max_abs_err_vs_float64_sequential": (y - ref).abs().max().item(),
                                         "relative_to_max_abs_y": (y - ref).abs().max().item() / scale}
R["scan_agreement_B2_L512_D64_N16"] = scan_err

# 메모리 모형(원소 수): 순차는 상태만, 결합 스캔은 (B,L,D,N)을 만든다
B_, L_, D_n, N_ = 2, 512, 64, 16
R["scan_memory_elems_B2_L512_D64_N16"] = {"sequential_state": B_ * D_n * N_, "associative_a_and_bu": 2 * B_ * L_ * D_n * N_,
                                         "ratio": 2 * L_}

# ---------------------------------------------------------------------------------------------
# 3. 산술: 모델 크기별 파라미터, FLOPs, 추론 상태 대 KV 캐시
# ---------------------------------------------------------------------------------------------
VOCAB = 50280  # 50277을 8의 배수로 올림(공식 코드 pad_vocab_size_multiple=8)
# 층수·너비: 논문 Table 12(GPT-3 규격: 12/768, 24/1024, 24/1536, 24/2048)의 층수를 2배(§3.4: 블록 두 개 = Transformer의 MHA+MLP 한 쌍)
# 2.8B는 공식 코드 MambaConfig 기본값(64, 2560). 이름의 크기는 논문 Table 3.
cfgs = {"130M": (24, 768), "370M": (48, 1024), "790M": (48, 1536), "1.4B": (48, 2048), "2.8B": (64, 2560)}
nominal = {"130M": 130e6, "370M": 370e6, "790M": 790e6, "1.4B": 1.4e9, "2.8B": 2.8e9}
params = {}
for k, (nl, d) in cfgs.items():
    tot = mi.lm_params(VOCAB, d, nl)
    blk = mi.block_params(d)
    params[k] = {"n_layer": nl, "d_model": d, "block_params": blk["total"], "three_ED2": 3 * 2 * d * d,
                 "three_ED2_share": 6 * d * d / blk["total"], "total_params_tied": tot, "ratio_to_nominal": tot / nominal[k]}
R["mamba_params"] = params

# Transformer(GPT-3 규격, 12D² 층 근사) 대조: 층당 12 d²
tf_cfg = {"125M": (12, 768), "350M": (24, 1024), "760M": (24, 1536), "1.3B": (24, 2048)}
R["transformer_params_12d2"] = {k: {"n_layer": nl, "d_model": d, "params_no_emb": 12 * d * d * nl,
                                    "with_tied_emb": 12 * d * d * nl + VOCAB * d} for k, (nl, d) in tf_cfg.items()}

# 토큰당 FLOPs(순전파, 블록 합) 와 스캔의 몫
fl = {}
for k, (nl, d) in cfgs.items():
    f = mi.block_flops_per_token(d)
    head = 2 * VOCAB * d
    fl[k] = {"per_block": f, "scan_share_of_block": f["scan"] / f["total"], "per_token_total": nl * f["total"] + head,
             "per_token_2x_params": 2 * mi.lm_params(VOCAB, d, nl)}
R["flops_per_token"] = fl

# 디코딩 한 토큰: Mamba(문맥 길이와 무관) 대 Transformer attention(문맥 L에 비례, 층당 4·L·d 추가)
dec = {}
for L in (2048, 8192, 32768, 131072):
    nl, d = tf_cfg["1.3B"]
    tf_extra = nl * 4 * L * d  # QK^T 2·L·d + AV 2·L·d
    tf_total = 2 * (12 * d * d * nl + VOCAB * d) + tf_extra
    mb = fl["1.4B"]["per_token_total"]
    dec[str(L)] = {"mamba_1.4B": mb, "transformer_1.3B": tf_total, "ratio_tf_over_mamba": tf_total / mb}
R["decode_flops_per_token_vs_context"] = dec

# 추론 상태 메모리 대 KV 캐시 (원소 수와 2바이트·4바이트일 때의 MB)
mem = {}
for (mk, tk) in (("1.4B", "1.3B"),):
    nl_m, d_m = cfgs[mk]
    nl_t, d_t = tf_cfg[tk]
    se = mi.ssm_state_elems(d_m, nl_m)
    ssm_only = nl_m * 2 * d_m * 16
    row = {"mamba_state_elems": se, "mamba_state_MB_bf16": se * 2 / 2**20, "mamba_ssm_state_only_MB_fp32": ssm_only * 4 / 2**20}
    rows = {}
    for L in (512, 2048, 8192, 32768, 131072):
        kv = mi.kv_cache_elems(d_t, nl_t, L)
        rows[str(L)] = {"kv_elems": kv, "kv_MB_bf16": kv * 2 / 2**20, "kv_over_state": kv / se}
    row["kv_cache_by_context"] = rows
    row["crossover_context_L"] = se / (2 * nl_t * d_t)  # KV = state 가 되는 L
    mem[f"{mk}_vs_{tk}"] = row
R["inference_state_vs_kv"] = mem

# 스캔의 HBM 원소 이동 모형: 융합 대 비융합
io = {}
for (Bsz, L, D, N) in ((1, 2048, 4096, 16), (1, 8192, 4096, 16), (1, 2048, 4096, 1)):
    f, u = mi.scan_hbm_elems(Bsz, L, D, N, True), mi.scan_hbm_elems(Bsz, L, D, N, False)
    io[f"B{Bsz}_L{L}_ED{D}_N{N}"] = {"fused": f, "unfused": u, "ratio": u / f,
                                     "materialized_state_MB_fp32": 2 * Bsz * L * D * N * 4 / 2**20}
R["scan_hbm_model"] = io

# 순차 재귀 대 FFT 합성곱의 FLOPs 모형 (원문 §3.3.2: O(BLDN) 대 O(BLD log L))
conv = {}
for L in (512, 4096, 65536):
    rec = 8 * 16  # per (position, channel), N=16
    # FFT 합성곱(채널당): 3번의 길이 2L FFT(각 약 5·2L·log2(2L) FLOPs) / L 위치 + 커널 생성 2·N 위치당
    fft = 3 * 5 * 2 * math.log2(2 * L) + 2 * 16
    conv[str(L)] = {"recurrence_flops_per_pos_ch": rec, "fft_conv_flops_per_pos_ch": fft, "ratio_rec_over_fft": rec / fft}
R["recurrence_vs_fft_flops_N16"] = conv


# 디코딩 한 단계가 읽고 쓰는 바이트 모형(메모리 대역폭이 병목이라는 가정). 가중치 bf16 읽기 + 상태: Mamba는 읽고 쓰기(2배), Transformer는 KV 읽기.
# 프롬프트 2048 + 생성 128(원문 E.5)의 평균 문맥 2112. Mamba 상태는 bf16으로 가정(공식 코드는 fp32 SSM 상태도 가능, 위 12 MB 참조).
nl_m, d_m = cfgs["1.4B"]
nl_t, d_t = tf_cfg["1.3B"]
W_m = 2 * mi.lm_params(VOCAB, d_m, nl_m)
W_t = 2 * (12 * d_t * d_t * nl_t + VOCAB * d_t)
S_m = 2 * mi.ssm_state_elems(d_m, nl_m)
KV_t = 2 * mi.kv_cache_elems(d_t, nl_t, 2112)
R["decode_bytes_per_step"] = {
    str(b): {"mamba_MB": (W_m + 2 * b * S_m) / 2**20, "transformer_MB": (W_t + b * KV_t) / 2**20,
             "ratio": (W_t + b * KV_t) / (W_m + 2 * b * S_m), "transformer_KV_total_GB": b * KV_t / 2**30}
    for b in (1, 2, 4, 8, 16, 32, 64, 128)}

json.dump(R, open("results.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: R[k] for k in ("zoh_exact_for_constant_input", "thm1_Abar_equals_1_minus_sigmoid", "thm1_Bbar_equals_sigmoid",
                                    "general_B_eq_minusA_gives_convex_combo", "Bbar_series_in_Delta", "Bbar_limit_inf")}, indent=1))
for k, v in params.items():
    print(k, v["total_params_tied"], round(v["ratio_to_nominal"], 3), round(v["three_ED2_share"], 3))
print(json.dumps(scan_err, indent=1))
print(json.dumps(mem, indent=1)[:1800])
print(json.dumps(io, indent=1))
print(json.dumps(R["decode_flops_per_token_vs_context"], indent=1))
print(json.dumps(R["recurrence_vs_fft_flops_N16"], indent=1))
print(json.dumps(R["decode_bytes_per_step"], indent=1))
