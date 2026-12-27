"""공식 설정 파일(data/configs/*.yaml, data/hf/*.json)과 논문 표 3·13·1 대조. 학습·추론 없이 정적 계산만 한다.
실행: python3 analysis/config_checks.py (olmo2 폴더 안에서). 결과: analysis/config_results.json
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFG = os.path.join(ROOT, "data", "configs")
HF = os.path.join(ROOT, "data", "hf")
out = {}


def read_scalar(path, key, top=False):
    """들여쓴 yaml 줄에서 'key: value'의 첫 번째 값을 문자열로 돌려준다(단순 설정용)."""
    pat = re.compile(r"^" + ("" if top else r"\s*") + re.escape(key) + r":\s*([^#\n]*)")
    for line in open(path):
        m = pat.match(line)
        if m:
            return m.group(1).strip()
    return None


# ---------------------------------------------------------- 1. 매개변수 수: 설정으로 계산해 HF 총합과 대조
def count_params(d, layers, n_heads, n_kv, ffn, vocab_padded):
    hd = d // n_heads
    kv = n_kv * hd
    attn = d * d + 2 * d * kv + d * d           # q, k, v, o (편향 없음)
    mlp = 3 * d * ffn                            # gate, up, down
    norms = d + d + d + kv                       # 어텐션 뒤 norm, MLP 뒤 norm, q-norm(전폭), k-norm(kv 폭)
    per_layer = attn + mlp + norms
    emb = vocab_padded * d
    return layers * per_layer + emb + emb + d    # 입력 임베딩 + 출력 행렬(공유 안 함) + 최종 norm


hf_total = {"7B": 7_298_617_344, "13B": 13_716_198_400, "32B": 32_234_279_936}
conf = {}
for sz, yml in (("7B", "OLMo2-7B-stage1.yaml"), ("13B", "OLMo2-13B-stage1.yaml")):
    p = os.path.join(CFG, yml)
    d = int(read_scalar(p, "d_model")); L = int(read_scalar(p, "n_layers")); H = int(read_scalar(p, "n_heads"))
    mlp2 = int(read_scalar(p, "mlp_hidden_size")); V = int(read_scalar(p, "embedding_size"))
    conf[sz] = dict(d=d, L=L, H=H, KV=H, ffn=mlp2 // 2, V=V, vocab_real=int(read_scalar(p, "vocab_size")))
h32 = json.load(open(os.path.join(HF, "OLMo-2-0325-32B_config.json")))
conf["32B"] = dict(d=h32["hidden_size"], L=h32["num_hidden_layers"], H=h32["num_attention_heads"], KV=h32["num_key_value_heads"],
                   ffn=h32["intermediate_size"], V=h32["vocab_size"], vocab_real=100278)
pc = {}
for sz, c in conf.items():
    n = count_params(c["d"], c["L"], c["H"], c["KV"], c["ffn"], c["V"])
    pc[sz] = {"config": c, "computed": n, "hf_safetensors_total": hf_total[sz], "diff": n - hf_total[sz]}
out["param_counts"] = pc

# 논문 Table 3과 설정의 대조
steps_tokens = {"7B": 928646 * 1024 * 4096, "13B": 596057 * 2048 * 4096, "32B": 721901 * 2048 * 4096}
out["stage1_tokens_from_steps_B"] = {k: round(v / 1e9, 1) for k, v in steps_tokens.items()}
out["stage1_epochs_over_3.90T_mix"] = {k: round(v / 3.90e12, 2) for k, v in steps_tokens.items()}

# ---------------------------------------------------------- 2. 학습률 일정
def cosine_lr(tokens, peak, warm_tokens, tmax, alpha_f=0.1):
    prog = (tokens - warm_tokens) / (tmax - warm_tokens)
    eta_min = alpha_f * peak
    return eta_min + 0.5 * (peak - eta_min) * (1 + math.cos(math.pi * prog))

s7 = os.path.join(CFG, "OLMo2-7B-stage1.yaml")
s13 = os.path.join(CFG, "OLMo2-13B-stage1.yaml")
warm = int(read_scalar(s7, "t_warmup"))
out["warmup"] = {"t_warmup_tokens": warm, "steps_at_7B_batch_1024x4096": warm / (1024 * 4096),
                 "steps_at_13B_batch_2048x4096": warm / (2048 * 4096), "paper_table3": "2000 steps (모든 크기)",
                 "7B_cfg_peak_lr": read_scalar(s7, "learning_rate"), "13B_cfg_peak_lr": read_scalar(s13, "learning_rate"),
                 "paper_table3_peak_lr": {"7B": 3.0e-4, "13B": 9.0e-4, "32B": 6.0e-4}}
lr7 = cosine_lr(steps_tokens["7B"], 3.0e-4, warm, 5e12)
lr13_if_3e4 = cosine_lr(steps_tokens["13B"], 3.0e-4, warm, 5e12)
lr13_if_9e4 = cosine_lr(steps_tokens["13B"], 9.0e-4, warm, 5e12)
w32 = 2000 * 2048 * 4096
lr32 = cosine_lr(steps_tokens["32B"], 6.0e-4, w32, 6.5e12)
st2_7 = read_scalar(os.path.join(CFG, "OLMo2-7B-stage2-seed42.yaml"), "learning_rate")
st2_13 = read_scalar(os.path.join(CFG, "OLMo2-13B-stage2-seed1110-100B.yaml"), "learning_rate")
out["stage2_start_lr"] = {
    "7B": {"cosine_formula_at_928646_steps": lr7, "config_stage2_lr": st2_7},
    "13B": {"formula_if_peak_3e-4": lr13_if_3e4, "formula_if_peak_9e-4": lr13_if_9e4, "config_stage2_lr": st2_13},
    "32B": {"formula_peak_6e-4_tmax_6.5T_at_6.056T": lr32, "note": "OLMo-core의 어닐링 스크립트는 체크포인트에서 LR을 읽어 시작(코드), 저장소에 값 없음"},
}

# ---------------------------------------------------------- 3. 중간학습 설정: 토큰 수, 단계 수, 믹스 구성
def parse_sources(path):
    unit = {"MT": 1e6, "BT": 1e9, "KT": 1e3}
    tot = {}
    blocks = []
    for line in open(path):
        m = re.match(r"\s*#SOURCE:\s*(\S+)\s*\(([\d.]+)(MT|BT|KT)\)", line)
        if m:
            name = m.group(1).split("preprocessed/")[-1]
            toks = float(m.group(2)) * unit[m.group(3)]
            blocks.append((name, toks))
    return blocks


def category(name):
    if name.startswith("dclm/"): return "DCLM"
    if name.startswith("tulu_flan"): return "FLAN"
    if name.startswith("stackexchange"): return "StackExchange"
    if name.startswith("pes2o"): return "peS2o"
    if name.startswith("olmo-mix") and "wiki" in name: return "Wiki"
    return "Math"


t13_paper = {"50B": {"DCLM": 47.2, "FLAN": 16.6, "StackExchange": 2.45, "peS2o": 5.85, "Wiki": 7.11, "Math": 20.8},
             "100B": {"DCLM": 50.2, "FLAN": 16.7, "StackExchange": 2.47, "peS2o": 9.52, "Wiki": 3.57, "Math": 17.5},
             "300B": {"DCLM": 51.9, "FLAN": 11.3, "StackExchange": 1.68, "peS2o": 19.4, "Wiki": 4.86, "Math": 10.8}}
comp = {}
for label, fn, batch_tokens, key in (("50B", "OLMo2-7B-stage2-seed42.yaml", 1024 * 4096, "50B"),
                                     ("100B", "OLMo2-13B-stage2-seed1110-100B.yaml", 2048 * 4096, "100B"),
                                     ("300B", "OLMo2-13B-stage2-seed2662-300B.yaml", 2048 * 4096, "300B")):
    p = os.path.join(CFG, fn)
    blocks = parse_sources(p)
    cat = {}
    for n, t in blocks:
        cat[category(n)] = cat.get(category(n), 0) + t
    total = sum(cat.values())
    stop = int(read_scalar(p, "stop_at").split()[0])
    comp[label] = {"mix_total_B": round(total / 1e9, 2), "stop_at_steps": stop, "tokens_trained_B": round(stop * batch_tokens / 1e9, 2),
                   "pct_from_yaml": {k: round(100 * v / total, 2) for k, v in cat.items()},
                   "pct_paper_table13": t13_paper[key],
                   "max_abs_pct_diff": round(max(abs(100 * cat.get(k, 0) / total - v) for k, v in t13_paper[key].items()), 2),
                   "lr": read_scalar(p, "learning_rate"), "seed": read_scalar(p, "seed", top=True),
                   "load_path": read_scalar(p, "load_path", top=True)}
out["stage2_composition"] = comp

# 원천별 반복 배수: 설정 파일의 SOURCE 합 / 논문 표 5의 원천 토큰 대 표 13의 Source %, Mix %가 암시하는 배수
SRC_TOK = {"DCLM": 752.0, "FLAN": 17.0, "StackExchange": 1.26, "peS2o": 58.6, "Wiki": 3.7, "Math": 10.7}
t13_src_pct = {"50B": {"DCLM": 3.23, "FLAN": 50, "StackExchange": 100, "peS2o": 5.15, "Wiki": 100, "Math": 100},
               "100B": {"DCLM": 6.85, "FLAN": 100, "StackExchange": 200, "peS2o": 16.7, "Wiki": 100, "Math": 200},
               "300B": {"DCLM": 20.78, "FLAN": 200, "StackExchange": 400, "peS2o": 100, "Wiki": 400, "Math": 400}}
mult = {}
for label, fn, key in (("50B", "OLMo2-7B-stage2-seed42.yaml", "50B"), ("100B", "OLMo2-13B-stage2-seed1110-100B.yaml", "100B"),
                       ("300B", "OLMo2-13B-stage2-seed2662-300B.yaml", "300B")):
    cat = {}
    for n, t in parse_sources(os.path.join(CFG, fn)):
        cat[category(n)] = cat.get(category(n), 0) + t / 1e9
    trained = comp[label]["tokens_trained_B"]
    rows_ = {}
    for k in SRC_TOK:
        yaml_pct_of_source = 100 * cat.get(k, 0) / SRC_TOK[k]
        implied_by_mix = t13_paper[key][k] / 100 * trained / SRC_TOK[k] * 100
        rows_[k] = {"yaml_source_pct": round(yaml_pct_of_source, 1), "table13_source_pct": t13_src_pct[key][k],
                    "implied_by_table13_mix_pct": round(implied_by_mix, 1)}
    mult[label] = rows_
out["stage2_repeat_multiples"] = mult

# 32B 어닐링 경로 목록(OLMo-core)이 13B·7B 설정과 같은 구성인지: 원천별 토큰 합 비교
a32 = {}
for label, fn13, fn32 in (("50B", "OLMo2-7B-stage2-seed42.yaml", "dolmino50.txt"), ("100B", "OLMo2-13B-stage2-seed1110-100B.yaml", "dolmino100.txt"),
                          ("300B", "OLMo2-13B-stage2-seed2662-300B.yaml", "dolmino300.txt")):
    def tot_by_cat(path):
        cat = {}
        for n, t in parse_sources(path):
            cat[category(n)] = cat.get(category(n), 0) + t / 1e9
        return cat
    c13 = tot_by_cat(os.path.join(CFG, fn13))
    c32 = tot_by_cat(os.path.join(ROOT, "data", "anneal32", fn32))
    a32[label] = {k: [round(c13.get(k, 0), 2), round(c32.get(k, 0), 2)] for k in SRC_TOK}
out["anneal32_vs_13B_yaml_tokens_B"] = a32

# 소핑 재료: 7B는 시드만 다른 3개, 13B는 100B 3개(시드 1110, 2662, 6209)와 300B 1개(2662)
out["soup_ingredients"] = {
    "7B": {"configs": ["seed42", "seed42069", "seed666"], "differ_only_in": "run_name과 seed (diff 확인)"},
    "13B": {"configs": ["100B seed1110", "100B seed2662", "100B seed6209", "300B seed2662"],
            "differ_only_in": "100B 세 개는 run_name과 seed만 다름(diff 확인). 300B는 같은 seed 2662라 100B seed2662와 데이터 순서의 앞부분이 겹칠 수 있음(추정)"},
    "32B_from_olmo_core_readme": {"ingredients": ["seed1110 100B", "seed2662 100B", "seed2662 300B"], "n": 3,
                                  "paper_and_hf_card": "100B 3개 + 300B 1개 = 4개"},
}
# 반복 필터 설정(3.1절)
out["repetition_filter_cfg"] = {"max_period": read_scalar(s7, "repetition_max_period"), "min_period": read_scalar(s7, "repetition_min_period"),
                                "max_count": read_scalar(s7, "repetition_max_count"), "paper": "1~13토큰 n-gram, 32회 이상 반복 문서 제거"}
# 표 1·3.3.3·3.4와 설정 대조
out["cfg_vs_paper"] = {
    "z_loss_cfg": read_scalar(s7, "auxiliary_loss_multiplier"), "z_loss_table1": "1e-5", "z_loss_text_3.3.3": "1e-4 * log^2 Z",
    "adamw_eps_cfg": read_scalar(s7, "eps"), "adamw_eps_paper": "1e-8",
    "weight_decay_cfg": read_scalar(s7, "weight_decay"), "decay_embeddings_cfg": read_scalar(s7, "decay_embeddings"),
    "decay_norm_and_bias_cfg": read_scalar(s7, "decay_norm_and_bias"),
    "rope_theta_cfg": read_scalar(s7, "rope_theta"), "layer_norm_eps_cfg": read_scalar(s7, "layer_norm_eps"),
    "init_cfg": (read_scalar(s7, "init_fn"), read_scalar(s7, "init_std"), read_scalar(s7, "init_cutoff_factor")),
    "max_grad_norm_cfg": read_scalar(s7, "max_grad_norm", top=True),
    "seed_stage1_cfg": read_scalar(s7, "seed", top=True),
}
with open(os.path.join(HERE, "config_results.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
