"""05 A1(모델별 디코딩 표), A2(원래형 대 흡수형 손익분기 일반식)의 닫힌 식 산술. 모델을 올리지 않는다.

`python3 extend_checks.py`는 extend_results.json을 쓰고 표를 출력한다.
`python3 extend_checks.py --verify`는 ../data/*.json(gitignore, 있을 때만)과 minimal_impl.HF_*_MODELS를 대조한다.
"""
import json
import sys
from pathlib import Path

from minimal_impl import (
    HF_GQA_MODELS, HF_MLA_MODELS, absorbed_pair_flops, break_even_limit, break_even_queries, decode_table_gqa,
    decode_table_mla, expanded_pair_flops, pair_gap, prefill_flops, restore_flops_per_key,
)

LENGTHS = [4096, 32768, 131072]


def verify(data_dir):
    bad = []
    for name, m in HF_MLA_MODELS.items():
        p = Path(data_dir) / m["file"]
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        got = (c["num_hidden_layers"], c["num_attention_heads"], c["kv_lora_rank"], c["qk_nope_head_dim"],
               c["qk_rope_head_dim"], c["v_head_dim"])
        want = (m["n_layers"], m["n_heads"], m["d_c"], m["d_nope"], m["d_rope"], m["d_v"])
        if got != want:
            bad.append((name, got, want))
    for name, m in HF_GQA_MODELS.items():
        p = Path(data_dir) / m["file"]
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        got = (c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["hidden_size"] // c["num_attention_heads"])
        if got != (m["n_layers"], m["n_heads"], m["n_kv"], m["d_head"]):
            bad.append((name, got))
    return bad


def main():
    here = Path(__file__).resolve().parent
    if "--verify" in sys.argv:
        bad = verify(here.parent / "data")
        print("mismatch:", bad)
        sys.exit(1 if bad else 0)
    out = {"decode": {}, "break_even": {}, "prefill": {}}
    for name, m in HF_MLA_MODELS.items():
        out["decode"][name] = {str(L): decode_table_mla(m, L) for L in LENGTHS}
    for name, m in HF_GQA_MODELS.items():
        out["decode"][name] = {str(L): decode_table_gqa(m, L) for L in LENGTHS}
    for name, m in HF_MLA_MODELS.items():
        H, dc, dh, dr, dv = m["n_heads"], m["d_c"], m["d_nope"], m["d_rope"], m["d_v"]
        out["break_even"][name] = dict(
            restore_flops_per_key=restore_flops_per_key(H, dc, dh, dv), pair_gap=pair_gap(H, dc, dh, dr, dv),
            absorbed_pair=absorbed_pair_flops(H, dc, dr), expanded_pair=expanded_pair_flops(H, dh, dr, dv),
            limit_Q=break_even_limit(dc, dh, dv),
            Q_by_K={str(K): break_even_queries(H, dc, dh, dr, dv, K) for K in (16, 64, 512, 4096, 32768, 131072)})
        out["prefill"][name] = {str(N): prefill_flops(H, dc, dh, dr, dv, N, "absorbed") / prefill_flops(H, dc, dh, dr, dv, N, "expanded")
                                for N in (1, 64, 512, 4096, 32768)}
    (here / "extend_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    gib = lambda b: b / 2 ** 30
    print("| 모델 | 층 | 캐시/토큰 (잠재, BF16) | 읽기 4K | 32K | 128K (GiB, 전 층, 잠재) | 펼친 캐시 읽기 128K (GiB) | 흡수형 FLOPs 128K (G) | FLOPs/byte |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in HF_MLA_MODELS:
        d = out["decode"][name]
        r = d["131072"]
        print(f"| {name} | {r['n_layers']} | {r['kv_bytes_per_token_latent']:,} B | {gib(d['4096']['read_bytes_latent']):.3f} | "
              f"{gib(d['32768']['read_bytes_latent']):.3f} | {gib(r['read_bytes_latent']):.2f} | {gib(r['read_bytes_expanded']):.1f} | "
              f"{r['flops_absorbed'] / 1e9:.1f} | {r['flops_per_byte_absorbed']:.0f} |")
    for name in HF_GQA_MODELS:
        d = out["decode"][name]; r = d["131072"]
        print(f"| {name} (GQA-8) | {r['n_layers']} | {r['kv_bytes_per_token']:,} B | {gib(d['4096']['read_bytes']):.3f} | "
              f"{gib(d['32768']['read_bytes']):.3f} | {gib(r['read_bytes']):.2f} | - | {r['flops'] / 1e9:.1f} | {r['flops_per_byte']:.0f} |")
    print()
    for name, b in out["break_even"].items():
        print(name, "limit Q* =", round(b["limit_Q"], 2), {K: round(q, 1) for K, q in b["Q_by_K"].items()},
              "prefill absorbed/expanded:", {N: round(v, 3) for N, v in out["prefill"][name].items()})


if __name__ == "__main__":
    main()
