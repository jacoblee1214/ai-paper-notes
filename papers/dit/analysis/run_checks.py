"""DiT 산술·성질 검산(학습 없음, CPU). 결과는 run_checks_results.json에 저장한다."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import minimal_impl as M  # noqa: E402

torch.set_default_dtype(torch.float64)
R = {}

# E1. 표 4의 Gflops와 파라미터 수 재계산
rows = []
for name, (g, pm, fid) in M.TABLE4.items():
    s, p = name.split("/")
    p = int(p)
    mine_g, mine_p = M.gmacs(s, p), M.params_m(s, p)
    rows.append(dict(model=name, paper_gflops=g, mine_gmacs=round(mine_g, 4), rel_err_pct=round(100 * (mine_g - g) / g, 3),
                     paper_params_M=pm, mine_params_M=round(mine_p, 3), rounds_equal=round(mine_p) == pm,
                     tokens=M.num_tokens(32, p)))
R["E1_table4"] = rows
R["E1_max_abs_rel_err_pct"] = max(abs(r["rel_err_pct"]) for r in rows)
R["E1_max_abs_rel_err_pct_excluding_S8"] = max(abs(r["rel_err_pct"]) for r in rows if r["model"] != "S/8")
R["E1_all_params_round_equal"] = all(r["rounds_equal"] for r in rows)
R["E1_gmacs_xl2_512"] = M.gmacs("XL", 2, input_size=64)

# E2. 블록 변형(XL/2): 논문 Gflops와 파라미터
want = {"in_context": (119.37, 449), "cross_attn": (137.62, 598), "adaln": (118.56, 600), "adaln_zero": (118.64, 675)}
R["E2_variants"] = {b: dict(paper_gflops=g, mine=round(M.gmacs("XL", 2, block=b), 3), paper_params_M=pm,
                            mine_params_M=round(M.params_m("XL", 2, block=b), 2)) for b, (g, pm) in want.items()}
R["E2_cross_attn_overhead_pct"] = round(100 * (M.gmacs("XL", 2, block="cross_attn") / M.gmacs("XL", 2) - 1), 2)

# E3. 패치 크기를 반으로 줄일 때의 배율
R["E3_ratios"] = {}
for s in CONF if (CONF := M.CONFIGS) else []:
    R["E3_ratios"][s] = dict(p8_to_p4=round(M.gmacs(s, 4) / M.gmacs(s, 8), 4), p4_to_p2=round(M.gmacs(s, 2) / M.gmacs(s, 4), 4))
# 변조 비용을 뺀 토큰 항만 보면 4배 이상인가
def tok_only(s, p):
    depth, d, _ = M.CONFIGS[s]
    T = M.num_tokens(32, p)
    return depth * (T * 12 * d * d + 2 * T * T * d)
R["E3_token_terms_only_XL"] = dict(p8_to_p4=round(tok_only("XL", 4) / tok_only("XL", 8), 4), p4_to_p2=round(tok_only("XL", 2) / tok_only("XL", 4), 4))
R["E3_params_XL_by_patch_M"] = {p: round(M.params_m("XL", p), 3) for p in (8, 4, 2)}

# E4. Gflops와 FID의 상관(표 4, n = 12)
g = np.array([v[0] for v in M.TABLE4.values()]); f = np.array([v[2] for v in M.TABLE4.values()])
pm = np.array([v[1] for v in M.TABLE4.values()], dtype=float)
def pear(x, y): return float(np.corrcoef(x, y)[0, 1])
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def fisher(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return [round(math.tanh(z - 1.96 * se), 3), round(math.tanh(z + 1.96 * se), 3)]
n = len(g)
R["E4_correlation"] = dict(
    n=n,
    pearson_gflops_fid=round(pear(g, f), 4), pearson_log10gflops_fid=round(pear(np.log10(g), f), 4),
    pearson_log10gflops_log10fid=round(pear(np.log10(g), np.log10(f)), 4), spearman_gflops_fid=round(pear(rank(g), rank(f)), 4),
    pearson_params_fid=round(pear(pm, f), 4), pearson_log10params_fid=round(pear(np.log10(pm), f), 4),
    fisher95_ci_log10gflops=fisher(pear(np.log10(g), f), n), fisher95_ci_gflops=fisher(pear(g, f), n),
    fisher95_ci_params=fisher(pear(pm, f), n))
# 두 변수 OLS: FID ~ 1 + log10 Gflops + log10 params (설명용, n = 12에 계수 3개)
X = np.c_[np.ones(n), np.log10(g), np.log10(pm)]
beta, *_ = np.linalg.lstsq(X, f, rcond=None)
res = f - X @ beta; r2 = 1 - (res @ res) / ((f - f.mean()) @ (f - f.mean()))
X1 = np.c_[np.ones(n), np.log10(g)]; b1, *_ = np.linalg.lstsq(X1, f, rcond=None); res1 = f - X1 @ b1
r2_1 = 1 - (res1 @ res1) / ((f - f.mean()) @ (f - f.mean()))
R["E4_ols"] = dict(beta_intercept_loggflops_logparams=[round(float(b), 3) for b in beta], r2_two_vars=round(float(r2), 4),
                   r2_loggflops_only=round(float(r2_1), 4), slope_loggflops_only=round(float(b1[1]), 3))
# 같은 크기에서 패치만 바꾼 쌍(파라미터 고정): Gflops 배수당 FID 변화
pairs = []
for s in ("S", "B", "L", "XL"):
    for a, b in (("8", "4"), ("4", "2")):
        ga, fa = M.TABLE4[f"{s}/{a}"][0], M.TABLE4[f"{s}/{a}"][2]
        gb, fb = M.TABLE4[f"{s}/{b}"][0], M.TABLE4[f"{s}/{b}"][2]
        pairs.append(dict(size=s, patch=f"{a}->{b}", gflops_x=round(gb / ga, 2), fid_a=fa, fid_b=fb, fid_drop_pct=round(100 * (fa - fb) / fa, 1)))
R["E4_patch_only_pairs"] = pairs
# 같은 Gflops 근방의 다른 구성 (논문: S/2와 B/4)
R["E4_similar_gflops_pairs"] = {"S/2": M.TABLE4["S/2"], "B/4": M.TABLE4["B/4"], "B/2": M.TABLE4["B/2"], "L/4": M.TABLE4["L/4"],
                                "B/8": M.TABLE4["B/8"], "S/4": M.TABLE4["S/4"], "XL/8": M.TABLE4["XL/8"], "L/8": M.TABLE4["L/8"]}
# 로그 Gflops 단조성: FID가 Gflops 순서와 어긋나는 쌍의 수
order = np.argsort(g); inv = 0
for i in range(n):
    for j in range(i + 1, n):
        if f[order[i]] < f[order[j]]: inv += 1
R["E4_discordant_pairs_of_66"] = inv

# 두 설계 손잡이(파라미터, 토큰 수)로 본 FID와, 비슷한 Gflops인데 FID가 크게 다른 쌍
tok = np.array([M.num_tokens(32, int(k.split("/")[1])) for k in M.TABLE4])
Xd = np.c_[np.ones(n), np.log10(pm), np.log10(tok)]
bd, *_ = np.linalg.lstsq(Xd, f, rcond=None); rd = f - Xd @ bd
R["E4_ols_params_tokens"] = dict(beta_intercept_logparams_logtokens=[round(float(b), 3) for b in bd],
                                 r2=round(float(1 - (rd @ rd) / ((f - f.mean()) @ (f - f.mean()))), 4),
                                 pearson_log10tokens_fid=round(pear(np.log10(tok), f), 4))
R["E4_matched_gflops_band_5_to_7.4"] = {k: dict(gflops=v[0], tokens=M.num_tokens(32, int(k.split("/")[1])), fid=v[2])
                                       for k, v in M.TABLE4.items() if 5.0 <= v[0] <= 7.4}

# E5. 샘플링 계산량과 학습 계산량
R["E5_sampling_tflops"] = dict(L2_1000=80.71 * 1000 / 1000, XL2_128=118.64 * 128 / 1000,
                               ratio=round(80.71 * 1000 / (118.64 * 128), 3))
R["E5_training_compute_gflops_at_400k"] = {k: float(f"{v[0] * 256 * 400e3 * 3:.3e}") for k, v in M.TABLE4.items()}
# XL/2 학습 처리량 주장(5.7 it/s, 배치 256, TPU v3-256)으로부터 추정한 하드웨어 이용률(가정 포함)
flops_per_s = 5.7 * 256 * 118.64 * 1e9 * 2 * 3  # MAC을 2 FLOP으로, 역전파 3배
peak = 128 * 123e12  # v3-256 = 코어 256개 = 칩 128개 x 칩당 123 TFLOPs(bf16), 가정
R["E5_xl2_mfu_estimate"] = dict(achieved_pflops=round(flops_per_s / 1e15, 3), assumed_peak_pflops=round(peak / 1e15, 2),
                                utilization_pct=round(100 * flops_per_s / peak, 2))
R["E5_cfg_doubles_cost_note"] = "공식 forward_with_cfg는 배치를 2배로 묶는다. 논문의 Gflops는 한 번의 순전파 기준"

# E6. 초기화 시점의 표본 활성 크기(깊이별 RMS): adaLN-Zero 대 변조를 무작위로 둔 adaLN
def rms(z): return float(z.detach().pow(2).mean().sqrt())
cfg0 = dict(input_size=16, patch=2, in_ch=4, d=256, depth=12, heads=8, num_classes=10)
torch.manual_seed(0)
out = {}
for label, block, zero_final in (("adaln_zero", "adaln_zero", False), ("adaln", "adaln", False)):
    m = M.DiT(M.Cfg(block=block, zero_final_linear=False, **cfg0))
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(mod.weight); torch.nn.init.zeros_(mod.bias)
    if block == "adaln_zero":
        for b in m.blocks:
            torch.nn.init.zeros_(b.mod[-1].weight); torch.nn.init.zeros_(b.mod[-1].bias)
    x = torch.randn(2, 4, 16, 16); t = torch.tensor([10.0, 700.0]); y = torch.tensor([1, 2])
    h = m.x_embed(M.patchify(x, 2)) + m.pos
    te, ye = m.embed_cond(t, y); c = te + ye
    r = [rms(h)]
    for b in m.blocks:
        h = b(h, c); r.append(rms(h))
    out[label] = dict(rms_by_depth=[round(v, 4) for v in r], final_over_input=round(r[-1] / r[0], 4),
                      output_rms=rms(m(x, t, y)))
R["E6_activation_rms_d256_N12_T64"] = out

# E7. 조건 주입 방식별 출력 민감도: 모든 가중치를 무작위(표준편차 0.2)로 두고 조건만 바꿨을 때의 상대 변화
def randomize(model, seed, std=0.2):
    g_ = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters(): p.copy_(torch.randn(p.shape, generator=g_) * std)
    return model
sens = {}
for block in ("adaln_zero", "adaln", "in_context", "cross_attn"):
    vals = []
    for seed in range(3):
        m = randomize(M.DiT(M.Cfg(block=block, input_size=8, patch=2, d=64, depth=4, heads=4, num_classes=10)), seed)
        x = torch.randn(2, 4, 8, 8, generator=torch.Generator().manual_seed(seed))
        a = m(x, torch.tensor([10.0, 10.0]), torch.tensor([1, 1]))
        b = m(x, torch.tensor([10.0, 10.0]), torch.tensor([7, 7]))
        vals.append(float((a - b).norm() / a.norm()))
    sens[block] = dict(mean=round(float(np.mean(vals)), 4), values=[round(v, 4) for v in vals])
R["E7_label_sensitivity_random_weights"] = sens

(HERE / "run_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps({k: R[k] for k in ("E1_max_abs_rel_err_pct", "E1_max_abs_rel_err_pct_excluding_S8", "E1_all_params_round_equal", "E2_cross_attn_overhead_pct",
                                    "E3_ratios", "E3_token_terms_only_XL", "E4_correlation", "E4_ols", "E4_ols_params_tokens", "E4_matched_gflops_band_5_to_7.4", "E4_discordant_pairs_of_66",
                                    "E5_xl2_mfu_estimate", "E6_activation_rms_d256_N12_T64", "E7_label_sensitivity_random_weights")}, indent=1, ensure_ascii=False))
