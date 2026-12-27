"""하이브리드 모델의 층당 상태와 KV 산술 표 (05 A2). 닫힌 식 산술만 한다. 모델을 올리거나 추론하지 않는다.

CONFIGS의 값은 각 HF 저장소의 config.json에서 읽은 것이다(2026-12-27, 파일 크기 1 MB 미만). 저장소 이름은 "repo".
`python3 config_table.py`는 results를 config_table_results.json에 쓰고 표를 출력한다.
`python3 config_table.py --verify`는 ../data/*.json(gitignore, 있을 때만)과 아래 값이 같은지 대조한다.

정의 (minimal_impl.state_elems와 같은 꼴):
  선형 층 하나의 디코딩 상태 = H_v d_k d_v (+ 합성곱 캐시 (K-1) * conv_dim)
  전역 attention 층 하나의 토큰당 KV = 2 n_kv d_head (GQA, 압축 없음), MLA는 kv_lora_rank + qk_rope_head_dim
  손익분기 길이 = 선형 층 상태 / 전역 층 토큰당 KV (이 길이를 넘으면 선형 층 하나가 전역 층 하나보다 작다)
"""
import json
import sys
from pathlib import Path

from minimal_impl import kv_cache_elems_per_token, state_elems

# conv: "qkv" = q, k, v를 이어 붙인 채널에 합성곱(conv_dim = 2 H_k d_k + H_v d_v), "sep" = q, k, v 각각(합성곱 채널 합이 같음)
CONFIGS = {
    "Qwen3-Next-80B-A3B": dict(
        repo="Qwen/Qwen3-Next-80B-A3B-Instruct", file="qwen3_next_80b.json", n_layers=48, n_full=12,
        Hk=16, Hv=32, dk=128, dv=128, conv_k=4, full=dict(kind="gqa", n_kv=2, d_head=256),
        note="3:1, full_attention_interval = 4"),
    "Qwen3.5-9B": dict(
        repo="Qwen/Qwen3.5-9B", file="qwen3_5_9b.json", n_layers=32, n_full=8,
        Hk=16, Hv=32, dk=128, dv=128, conv_k=4, full=dict(kind="gqa", n_kv=4, d_head=256),
        note="3:1, text_config"),
    "Qwen3.5-27B": dict(
        repo="Qwen/Qwen3.5-27B", file="qwen3_5_27b.json", n_layers=64, n_full=16,
        Hk=16, Hv=48, dk=128, dv=128, conv_k=4, full=dict(kind="gqa", n_kv=4, d_head=256),
        note="3:1, text_config"),
    "Olmo-Hybrid-7B": dict(
        repo="allenai/Olmo-Hybrid-7B", file="olmo_hybrid_7b.json", n_layers=32, n_full=8,
        Hk=30, Hv=30, dk=96, dv=192, conv_k=4, full=dict(kind="gqa", n_kv=30, d_head=128),
        note="3:1, linear_allow_neg_eigval = true"),
    "Kimi-Linear-48B-A3B": dict(
        repo="moonshotai/Kimi-Linear-48B-A3B-Instruct", file="kimi_linear_48b.json", n_layers=27, n_full=7,
        Hk=32, Hv=32, dk=128, dv=128, conv_k=4,
        full=dict(kind="mla", kv_lora_rank=512, qk_rope_head_dim=64, n_head=32, qk_nope_head_dim=128, v_head_dim=128),
        note="KDA(채널별 감쇠) 20층 + MLA 7층, 전역 층 위치 4, 8, ..., 24, 27"),
}
LENGTHS = [4096, 32768, 131072, 1048576]


def kv_per_token(full, expanded=False):
    if full["kind"] == "gqa":
        return kv_cache_elems_per_token(full["n_kv"], full["d_head"])
    if expanded:  # MLA를 풀어서 헤드별 K, V를 캐시하는 구현(HF eager 경로)이 쓰는 크기
        return full["n_head"] * (full["qk_nope_head_dim"] + full["qk_rope_head_dim"] + full["v_head_dim"])
    return full["kv_lora_rank"] + full["qk_rope_head_dim"]  # 압축 캐시


def row(name, c):
    S = c["Hv"] * c["dk"] * c["dv"]
    conv_dim = 2 * c["Hk"] * c["dk"] + c["Hv"] * c["dv"]
    conv = (c["conv_k"] - 1) * conv_dim
    kv = kv_per_token(c["full"])
    n_lin = c["n_layers"] - c["n_full"]
    r = dict(model=name, repo=c["repo"], n_layers=c["n_layers"], n_linear=n_lin, n_full=c["n_full"],
             state_S=S, conv_cache=conv, state_per_layer=S + conv, kv_per_token_per_full_layer=kv,
             break_even_S_only=S / kv, break_even_with_conv=(S + conv) / kv,
             state_total=n_lin * (S + conv), kv_per_token_total=c["n_full"] * kv)
    if c["full"]["kind"] == "mla":
        r["kv_per_token_per_full_layer_expanded"] = kv_per_token(c["full"], expanded=True)
    # 같은 층 수가 모두 같은 전역 층인 모델 대비 (같은 KV 모양을 가정): 총 캐시 원소 수
    r["by_length"] = {}
    for L in LENGTHS:
        tot = r["state_total"] + c["n_full"] * L * kv
        base = c["n_layers"] * L * kv
        r["by_length"][L] = dict(total_elems=tot, all_full_elems=base, ratio=tot / base,
                                 bytes_bf16=2 * tot, bytes_state_fp32=4 * r["state_total"] + 2 * c["n_full"] * L * kv)
    # 상태 합성곱을 뺀 순수 S, 선형 층 비율
    r["linear_fraction"] = n_lin / c["n_layers"]
    return r


def results():
    return [row(n, c) for n, c in CONFIGS.items()]


def verify(data_dir):
    """data/의 config.json이 CONFIGS와 같은지 확인. 없는 파일은 건너뛴다. 불일치 목록을 반환."""
    bad = []
    for name, c in CONFIGS.items():
        p = Path(data_dir) / c["file"]
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        t = j.get("text_config", j)
        if "linear_attn_config" in t:
            la = t["linear_attn_config"]
            got = dict(n_layers=t["num_hidden_layers"], n_full=len(la["full_attn_layers"]), Hk=la["num_heads"], Hv=la["num_heads"],
                       dk=la["head_dim"], dv=la["head_dim"], conv_k=la["short_conv_kernel_size"])
            assert len(la["kda_layers"]) + len(la["full_attn_layers"]) == t["num_hidden_layers"]
            f = c["full"]
            if (t["kv_lora_rank"], t["qk_rope_head_dim"], t["num_attention_heads"], t["qk_nope_head_dim"], t["v_head_dim"]) != \
                    (f["kv_lora_rank"], f["qk_rope_head_dim"], f["n_head"], f["qk_nope_head_dim"], f["v_head_dim"]):
                bad.append((name, "mla"))
        else:
            n = t["num_hidden_layers"]
            if "layer_types" in t:
                n_full = sum(1 for x in t["layer_types"] if x == "full_attention")
            else:
                n_full = n // t["full_attention_interval"]
            got = dict(n_layers=n, n_full=n_full, Hk=t["linear_num_key_heads"], Hv=t["linear_num_value_heads"],
                       dk=t["linear_key_head_dim"], dv=t["linear_value_head_dim"], conv_k=t["linear_conv_kernel_dim"])
            d_head = t.get("head_dim", t["hidden_size"] // t["num_attention_heads"])
            if (t["num_key_value_heads"], d_head) != (c["full"]["n_kv"], c["full"]["d_head"]):
                bad.append((name, "gqa", t["num_key_value_heads"], d_head))
        for k, v in got.items():
            if c[k] != v:
                bad.append((name, k, c[k], v))
    return bad


def gib(x):
    return x / 2 ** 30


def main():
    here = Path(__file__).resolve().parent
    if "--verify" in sys.argv:
        bad = verify(here.parent / "data")
        print("mismatch:", bad)
        sys.exit(1 if bad else 0)
    res = results()
    (here / "config_table_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("| 모델 | 층 (선형 + 전역) | 선형 층당 상태 S (+ 합성곱) | 전역 층 토큰당 KV | 손익분기 길이 (S만 / 합성곱 포함) | 총 캐시, 4K | 32K | 128K | 1M (bf16 GiB, 전역 층만 있는 같은 깊이 대비 %) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in res:
        cells = [f"{gib(r['by_length'][L]['bytes_bf16']):.2f} ({100 * r['by_length'][L]['ratio']:.0f}%)" for L in LENGTHS]
        print(f"| {r['model']} | {r['n_layers']} ({r['n_linear']} + {r['n_full']}) | {r['state_S']:,} (+ {r['conv_cache']:,}) | "
              f"{r['kv_per_token_per_full_layer']:,} | {r['break_even_S_only']:.0f} / {r['break_even_with_conv']:.0f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
