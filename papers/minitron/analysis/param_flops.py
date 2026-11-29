"""설정표(표 5, 10, 12, 19)에서 파라미터 수·FLOPs를 다시 계산하고, 40배 토큰·1.8배 비용 주장을 검산한다.
실행: python3 param_flops.py  ->  param_flops_results.json (analysis/ 안에서 실행)
순수 산술이라 수 초, 메모리 수십 MB."""
import json, itertools

V = 256_000          # 어휘 크기 (표 5 캡션)
DH = 128             # head dim (15B: 6144/48). 논문에 명시 없음, 15B 설정에서 역산
OUT = {}


def params(L, d, H, G, ffn, dh=DH, V=V, untied=True):
    """GQA attention(q,o: d*H*dh, k,v: d*G*dh) + 2-matrix MLP(squared ReLU, 게이트 없음) + 임베딩(입력·출력 분리)."""
    attn = 2 * d * H * dh + 2 * d * G * dh
    mlp = 2 * d * ffn
    nonemb = L * (attn + mlp)
    emb = (2 if untied else 1) * V * d
    return nonemb, emb, nonemb + emb


# 1. 표 5 재계산
T5 = {  # L, d, H, G, ffn, 논문 총파라미터(B), 논문 비임베딩(B)
    "Nemotron-4 15B": (32, 6144, 48, 8, 24576, 15.6, 12.5),
    "Nemotron-3 8B": (32, 4096, 32, 32, 16384, 8.5, 6.4),
    "Minitron 8B": (32, 4096, 48, 8, 16384, 8.27, 6.2),
    "Minitron 4B": (32, 3072, 24, 8, 9216, 4.19, 2.6),
}
t5 = {}
for k, (L, d, H, G, f, tot, ne) in T5.items():
    n, e, t = params(L, d, H, G, f)
    t5[k] = {"nonemb_B": round(n / 1e9, 3), "emb_B": round(e / 1e9, 3), "total_B": round(t / 1e9, 3),
             "paper_total_B": tot, "paper_nonemb_B": ne,
             "total_err_pct": round(100 * (t / 1e9 / tot - 1), 2)}
OUT["table5"] = t5

# 2. 표 10: 15B에서 16개 층을 제거한 깊이 가지치기 = 9.39B?
n, e, t = params(32 - 16, 6144, 48, 8, 24576)
OUT["table10_depth16"] = {"computed_B": round(t / 1e9, 3), "paper_B": 9.39}

# 3. 표 12 탐색 공간을 열거해 표 19의 후보 수(8B: 15개, 4B: 18개)를 재현하는가
def enumerate_space(layers, heads, emb, target, tol=0.05, G=8):
    res = []
    for L, H, d in itertools.product(layers, heads, emb):
        for fac in (2.5, 3, 3.5, 4):
            ffn = int(fac * d)
            if H % G:
                continue
            n, e, t = params(L, d, H, G, ffn)
            res.append((L, H, fac, d, ffn, t))
    ok = [r for r in res if abs(r[5] / target - 1) <= tol]
    return res, ok

res8_as_written, ok8_as_written = enumerate_space([29, 30, 31, 32], [32, 48], [4096, 4680, 5120, 5632, 6144], 8e9)
# 표 12의 4680은 표 19가 쓰는 4608의 오기로 보임(표 19에 4680은 없고 4608만 있다). 4608로 바꿔 다시 열거
res8, ok8 = enumerate_space([29, 30, 31, 32], [32, 48], [4096, 4608, 5120, 5632, 6144], 8e9)
res4, ok4 = enumerate_space([29, 30, 31, 32], [24, 32, 48], [2560, 3072, 3584, 4096, 4608], 4e9)
T19 = [(32, 32, 12800, 5120), (32, 32, 13824, 4608), (32, 48, 11520, 4608), (32, 48, 16384, 4096),
       (31, 32, 12800, 5120), (31, 32, 16128, 4608), (31, 48, 13824, 4608), (31, 48, 16384, 4096),
       (30, 32, 12800, 5120), (30, 32, 16128, 4608), (30, 48, 13824, 4608), (30, 48, 16384, 4096),
       (29, 32, 12800, 5120), (29, 32, 16128, 4608), (29, 48, 13824, 4608)]
mine8 = {(r[0], r[1], r[4], r[3]) for r in ok8}
t19 = []
for L, H, f, d in T19:
    n, e, t = params(L, d, H, 8, f)
    t19.append({"L": L, "H": H, "ffn": f, "d": d, "params_B": round(t / 1e9, 3),
                "within_5pct_of_8B": abs(t / 8e9 - 1) <= 0.05, "ffn_over_d": round(f / d, 3)})
OUT["table19"] = {
    "search_space_size_8B": len(res8), "feasible_by_my_enumeration_8B": len(ok8), "paper_feasible_8B": 15,
    "feasible_8B_with_4680_as_written": len(ok8_as_written),
    "paper_list_in_my_feasible": len(set((L, H, f, d) for L, H, f, d in T19) & mine8),
    "mine_not_in_paper": sorted(map(list, mine8 - set(T19))),
    "paper_not_in_mine": sorted(map(list, set(T19) - mine8)),
    "rows": t19,
    "search_space_size_4B": len(res4), "feasible_by_my_enumeration_4B": len(ok4), "paper_feasible_4B": 18,
    "note_header": "표 19의 'MLP Exp. Factor' 열 값은 배수가 아니라 MLP hidden 크기(= 배수 x emb)다."}

# 4. FLOPs. 학습 한 스텝 = batch 1152 x seq 4096 (Nemotron-4 설정; seq는 논문에 없음, 아래로 역산)
B, S = 1152, 4096
tok_step = B * S
fl = {}
for k, paper in (("Nemotron-4 15B", 4.4e17), ("Nemotron-3 8B", 2.5e17), ("Minitron 4B", 1.2e17)):
    L, d, H, G, f, *_ = T5[k]
    n, e, t = params(L, d, H, G, f)
    sixN_total = 6 * t * tok_step
    sixN_noinemb = 6 * (n + e / 2) * tok_step     # 입력 임베딩은 조회라 FLOPs 없음, 출력 헤드만
    attn = 12 * L * S * (H * DH) * tok_step / 2   # 점수·값 곱, causal 평균 S/2
    fl[k] = {"paper": paper, "6N_total": round(sixN_total / 1e17, 3), "6N_no_input_emb": round(sixN_noinemb / 1e17, 3),
             "6N_total_plus_attn": round((sixN_total + attn) / 1e17, 3),
             "ratio_6N_total_over_paper": round(sixN_total / paper, 3)}
OUT["flops_per_step_e17"] = fl
OUT["tokens_per_step"] = tok_step
OUT["400_steps_tokens_B"] = round(400 * tok_step / 1e9, 3)
OUT["4000_steps_tokens_B"] = round(4000 * tok_step / 1e9, 2)
OUT["94B_in_steps"] = round(94e9 / tok_step)

# 5. 40배 토큰
OUT["token_ratios"] = {
    "Nemotron-3 8B 3.8T / Minitron 94B": round(3.8e12 / 94e9, 1),
    "Llama-3 8B >15T / 94B": round(15e12 / 94e9, 1),
    "Mistral 8T / 94B": round(8e12 / 94e9, 1),
    "Gemma 7B 6T / 94B": round(6e12 / 94e9, 1),
    "4B 비교: Phi-2 1.4T / 94B": round(1.4e12 / 94e9, 1),
    "4B 비교: Gemma 2B 3T / 94B": round(3e12 / 94e9, 1),
    "4B 비교: Qwen2 1.5B 7T / 94B": round(7e12 / 94e9, 1),
    "4B 비교: MiniCPM 1.1T / 94B": round(1.1e12 / 94e9, 1),
    "15B 사전학습 8T / 94B (같은 데이터 8T 기준)": round(8e12 / 94e9, 1),
}

# 6. 1.8배 가족 비용 (논문 식)과 대안 계정
f15, f8, f4 = 4.4, 2.5, 1.2
OUT["family_paper_formula"] = {"scratch": f15 + f8 + f4, "minitron": round(f15 + f8 / 40 + f4 / 40, 3),
                               "saving": round((f15 + f8 + f4) / (f15 + f8 / 40 + f4 / 40), 3),
                               "upper_bound_if_siblings_free": round((f15 + f8 + f4) / f15, 3)}
# 6N 계산으로
def c6(Np, tok): return 6 * Np * tok
def cdist(Ns, Nt, tok): return (6 * Ns + 2 * Nt) * tok     # 학생 학습 + 교사 순전파
N15 = params(32, 6144, 48, 8, 24576)[2]
N8m = params(32, 4096, 48, 8, 16384)[2]
N8s = params(32, 4096, 32, 32, 16384)[2]
N4m = params(32, 3072, 24, 8, 9216)[2]
T15 = 8e12
scen = {}
# A: 논문 가정(형제가 15B와 같은 8T 토큰으로 처음부터)
A_scratch = c6(N15, T15) + c6(N8s, T15) + c6(N4m, T15)
A_min = c6(N15, T15) + c6(N8s, T15 / 40) + c6(N4m, T15 / 40)
scen["A_paper_assumption_6N"] = {"saving": round(A_scratch / A_min, 3)}
# B: 실제 소비한 토큰. 형제 처음부터 = Nemotron-3 8B 3.8T(4B는 같은 3.8T 가정), Minitron = 94B, 교사 순전파 포함
B_scratch = c6(N15, T15) + c6(N8s, 3.8e12) + c6(N4m, 3.8e12)
B_min_noteacher = c6(N15, T15) + c6(N8m, 94e9) + c6(N4m, 94e9)
B_min_teacher = c6(N15, T15) + cdist(N8m, N15, 94e9) + cdist(N4m, N15, 94e9)
# 탐색 비용: 후보 15개(8B)와 18개(4B)를 1.8B 토큰(=400 스텝 x 4.72M)씩 증류
tok_lw = 400 * tok_step
search8 = 15 * cdist(N8m, N15, tok_lw)
search4 = 18 * cdist(N4m, N15, tok_lw)
B_min_all = B_min_teacher + search8 + search4
scen["B_actual_tokens"] = {
    "scratch_total_e23": round(B_scratch / 1e23, 3),
    "minitron_no_teacher_e23": round(B_min_noteacher / 1e23, 3),
    "minitron_with_teacher_e23": round(B_min_teacher / 1e23, 3),
    "minitron_with_teacher_and_search_e23": round(B_min_all / 1e23, 3),
    "saving_no_teacher": round(B_scratch / B_min_noteacher, 3),
    "saving_with_teacher": round(B_scratch / B_min_teacher, 3),
    "saving_with_teacher_and_search": round(B_scratch / B_min_all, 3)}
# C: 형제 모델 하나의 한계 비용(15B가 이미 있다고 보고)
one8_scratch = c6(N8s, 3.8e12)
one8_min = cdist(N8m, N15, 94e9)
scen["C_marginal_one_model_8B"] = {
    "token_ratio": round(3.8e12 / 94e9, 1),
    "flops_ratio_with_teacher": round(one8_scratch / one8_min, 1),
    "flops_ratio_with_teacher_and_search": round(one8_scratch / (one8_min + search8), 1),
    "search_share_pct": round(100 * search8 / (one8_min + search8), 1)}
# D: 형제가 n개일 때 손익분기(형제 1개만 필요하면 15B 사전학습 비용이 통째로 얹힌다)
one8_total_min = c6(N15, T15) + one8_min + search8
scen["D_only_8B_needed"] = {
    "scratch_8B_e23": round(one8_scratch / 1e23, 3),
    "minitron_incl_15B_pretrain_e23": round(one8_total_min / 1e23, 3),
    "ratio": round(one8_scratch / one8_total_min, 3)}
OUT["family_scenarios"] = scen
OUT["distill_vs_conventional_iso_compute"] = {}
# 7. 표 11 'iso-compute': 증류 100B 토큰 = 일반 학습 150B 토큰이 같은 연산인가
for name, Ns, nonemb in (("4B total params", N4m, False),):
    pass
Ns = N4m
Nt = N15
dist_per_tok = 6 * Ns + 2 * Nt
conv_per_tok = 6 * Ns
OUT["distill_vs_conventional_iso_compute"] = {
    "paper_ratio_150_over_100": 1.5,
    "my_ratio_total_params": round(dist_per_tok / conv_per_tok, 2),
    "equiv_conventional_tokens_for_100B_distill_B": round(100 * dist_per_tok / conv_per_tok, 0),
    "ratio_nonemb_only": round((6 * 2.62e9 + 2 * 12.5e9) / (6 * 2.62e9), 2),
    "note": "교사 순전파를 15B 전체로 계산. 로짓을 캐시하거나 교사를 더 싸게 돌리면 비율이 낮아진다(논문은 방법을 쓰지 않음)."}

json.dump(OUT, open("param_flops_results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in OUT.items() if k != "table19"}, indent=1, ensure_ascii=False))
print({k: v for k, v in OUT["table19"].items() if k != "rows"})
