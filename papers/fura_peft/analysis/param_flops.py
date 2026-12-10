"""FuRA 학습 파라미터 수, 토큰당 FLOPs, 활성값 저장량 재계산 (정수 산술, 모델 가중치 없음)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}

# ---- 모델 형상 (공개 config 값) -------------------------------------------------------------
MODELS = {
    "LLaMA-3-8B": dict(L=32, h=4096, inter=14336, kv=1024, total=8_030_261_248),
    "LLaMA-2-7B": dict(L=32, h=4096, inter=11008, kv=4096, total=6_738_415_616),
}


def modules(m):
    h, i, kv = m["h"], m["inter"], m["kv"]
    # 이름: (in, out)
    return {"q": (h, h), "k": (h, kv), "v": (h, kv), "o": (h, h),
            "gate": (h, i), "up": (h, i), "down": (i, h)}


def closest_pair(d):
    best = (1, d)
    for a in range(1, int(d ** 0.5) + 1):
        if d % a == 0 and abs(d // a - a) < abs(best[1] - best[0]):
            best = (a, d // a)
    return best


def lora(m, r, names):
    mod = modules(m)
    return m["L"] * sum(r * (mod[n][0] + mod[n][1]) for n in names)


def dora(m, r, names):
    mod = modules(m)
    return lora(m, r, names) + m["L"] * sum(mod[n][1] for n in names)


def fura(m, bsel):
    """bsel: 모듈 이름 -> 블록 폭 b.  학습 수 = in*(b+1)  (R: in*b, S: in). 논문 D.5 식."""
    mod = modules(m)
    return m["L"] * sum(mod[n][0] * (bsel[n] + 1) for n in mod)


def code_default_b(m):
    """공식 코드 기본값(factorize_by_head=True, 입력 분해 미지정): o_proj는 (heads, head_dim), 나머지는 가장 가까운 인수쌍."""
    mod = modules(m)
    b = {}
    for n, (din, _) in mod.items():
        if n == "o":
            b[n] = 128                  # (32, 128): head_dim
        else:
            b[n] = closest_pair(din)[1]  # 큰 쪽 인수가 b (4096 -> 64, 14336 -> 128, 11008 -> 128)
    return b


def pct(tr, tot):
    return {"of_base": 100 * tr / tot, "of_base_plus_adapter": 100 * tr / (tot + tr)}


five = ["q", "k", "v", "gate", "down"]  # placeholder, 아래에서 LLM-Adapters 관례로 덮어씀
five = ["q", "k", "v", "up", "down"]    # LLM-Adapters 관례: q,k,v,up,down (논문 D.2)
allm = ["q", "k", "v", "o", "gate", "up", "down"]

t = {}
for name, m in MODELS.items():
    d = {}
    for r in (32, 64, 128):
        d[f"LoRA_r{r}_5mod"] = {"params": lora(m, r, five), **pct(lora(m, r, five), m["total"])}
    d["DoRA_r64_5mod"] = {"params": dora(m, 64, five), **pct(dora(m, 64, five), m["total"])}
    d["LoRA_r64_7mod"] = {"params": lora(m, 64, allm), **pct(lora(m, 64, allm), m["total"])}
    bdef = code_default_b(m)
    d["FuRA_code_default"] = {"b": bdef, "params": fura(m, bdef), **pct(fura(m, bdef), m["total"])}
    ball64 = {n: 64 for n in modules(m)}
    bclosest = {n: closest_pair(modules(m)[n][0])[1] for n in modules(m)}
    d["FuRA_all_closest_pair"] = {"b": bclosest, "params": fura(m, bclosest), **pct(fura(m, bclosest), m["total"])}
    bhead = {n: 128 for n in ("q", "k", "v", "o")}
    bhead.update({"gate": closest_pair(4096)[1], "up": closest_pair(4096)[1], "down": bclosest["down"]})
    d["FuRA_paper_D6_text_default(QKVO=(32,128))"] = {"b": bhead, "params": fura(m, bhead), **pct(fura(m, bhead), m["total"])}
    t[name] = d
out["param_counts"] = t

# 논문 표와 대조 (보고된 값)
paper = {
    "LLaMA-3-8B": {"LoRA_r64": 1.39, "DoRA_r64": 1.42, "PiSSA_r128": 1.39, "FuRA": 1.46},
    "LLaMA-2-7B": {"LoRA_r64": 3.33, "DoRA_r64": 3.34, "PiSSA_r128": 3.33, "FuRA": 1.53},
}
out["paper_reported_percent"] = paper

# ---- Table 20 (LLaMA-3-8B): b=8 / b=1 ----------------------------------------------------
m = MODELS["LLaMA-3-8B"]
t20 = {}
for b in (8, 1):
    bs = {n: b for n in modules(m)}
    tr = fura(m, bs)
    t20[f"b={b}"] = {"params": tr, **pct(tr, m["total"])}
t20["paper_labels"] = {"Unbalanced(b=8)": 0.03, "Extreme(b=1)": 0.14}
out["table20_params"] = t20

# ---- D.5 LLaVA (LLaMA-2-7B 언어 모델, 총 7.06B) ---------------------------------------------
m2 = MODELS["LLaMA-2-7B"]
tr_d5 = 32 * (6 * 4096 * 65 + 11008 * 129)
out["D5_llava"] = {"params": tr_d5, "percent_of_7.06B": 100 * tr_d5 / 7.06e9, "paper": 1.37}

# ---- 토큰당 FLOPs (LLaMA-3-8B, 선형층만, 곱셈-덧셈 = 2 FLOPs) -------------------------------
m = MODELS["LLaMA-3-8B"]
mod = modules(m)
bdef = code_default_b(m)


def per_layer_flops(kind, r=64):
    fwd = bwd = 0
    for n, (di, do) in mod.items():
        dense = 2 * di * do
        if kind == "full":
            fwd += dense; bwd += 2 * dense
        elif kind == "lora":
            if n in ("o", "gate"):   # LLM-Adapters 5모듈 관례: q,k,v,up,down만
                fwd += dense; bwd += dense      # 어댑터 없음: dgrad만
                continue
            ad = 2 * r * (di + do)
            fwd += dense + ad; bwd += dense + 2 * ad
        elif kind in ("fura_eff", "fura_naive"):
            b = bdef[n]
            rs = 2 * di * b                      # R-단계: n 블록 x (b x b) = di*b MAC
            fwd += dense + rs
            bwd += dense + 2 * rs                 # L^T g (dgrad) + R의 dgrad·wgrad
            if kind == "fura_naive":
                bwd += dense                      # 스케일된 L의 밀집 wgrad까지 계산됨
        elif kind == "svd_ft":
            fwd += 2 * dense; bwd += 4 * dense   # 정방 U, Sigma V^T 두 번의 밀집 곱, 둘 다 wgrad (V^T만 학습이면 일부 생략)
    return fwd, bwd


fl = {}
for kind in ("full", "lora", "fura_eff", "fura_naive"):
    f, b_ = per_layer_flops(kind)
    fl[kind] = {"fwd_GFLOP_per_token": m["L"] * f / 1e9, "bwd_GFLOP_per_token": m["L"] * b_ / 1e9,
                "fwd_bwd_GFLOP_per_token": m["L"] * (f + b_) / 1e9}
base = fl["full"]["fwd_bwd_GFLOP_per_token"]
for k in fl:
    fl[k]["ratio_to_full"] = fl[k]["fwd_bwd_GFLOP_per_token"] / base
out["flops_per_token_LLaMA3_8B_linear_only"] = fl
out["flops_note"] = ("fura_eff: 작은 활성값에 S를 곱하는 경로(논문 부록 B.2 식, 공식 Triton 커널). "
                     "fura_naive: 공식 코드의 기본 torch 경로(btt_l * btt_s를 밀집으로 만든 뒤 bmm)에서 "
                     "autograd가 스케일된 L의 밀집 wgrad를 계산한다고 보고 센 값. 실제 측정은 하지 않았다.")

# ---- 활성값: 모듈 하나가 역전파용으로 추가로 저장하는 원소 수 (토큰당) -------------------------
act = {}
di = 4096
act["LoRA_r64_Ax"] = 64
act["FuRA_z=R x (n*r=d_in)"] = di
act["ratio_FuRA_over_LoRA_extra_stash"] = di / 64
act["note"] = ("논문 부록 B.2는 LoRA가 입력 x를 추가로 저장한다고 하지만, 같은 x는 기본층과 공유된다(드롭아웃 없을 때). "
               "FuRA도 R의 wgrad를 위해 x가, S의 기울기를 위해 z가 필요하다. 토큰당 추가 저장은 FuRA가 크다.")
out["activation_stash_elems_per_token_per_module"] = act

# ---- 학습 상태 메모리 (바이트) -------------------------------------------------------------
st = {}
for key, tr in (("LoRA_r64_5mod", lora(m, 64, five)), ("FuRA_code_default", fura(m, bdef))):
    st[key] = {"trainable_params": tr, "fp32_param+grad+adam(16B)_GB": tr * 16 / 1e9}
st["paper_Table1_gap_GB(LoRA-FuRA)"] = 26.8 - 22.7
out["trainable_state_memory"] = st

# ---- Table 1 비율 ---------------------------------------------------------------------------
out["table1_ratios"] = {"step_full/fura": 0.201 / 0.046, "mem_full/fura": 76.9 / 22.7,
                        "paper_says": {"step": 4.3, "mem": 3.4}}

with open(os.path.join(HERE, "param_flops_results.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
