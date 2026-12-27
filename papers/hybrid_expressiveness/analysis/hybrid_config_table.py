"""하이브리드 구조 비교표의 이론 열 (05 A2, P1 ①–⑤). HF config.json의 층 패턴을 정의 2.3 꼴로 읽어 정리 1.1의 적용 범위를 표로 만든다.

CONFIGS는 각 HF 저장소의 config.json(2026-12-27, 1 MB 미만)에서 읽은 값이다. 모델을 올리거나 추론하지 않는다.
`python3 hybrid_config_table.py`는 hybrid_config_table_results.json을 쓰고 표를 출력한다.
`python3 hybrid_config_table.py --verify`는 ../data/*.json(gitignore, 있을 때만)과 CONFIGS가 같은지 대조한다.

열 정의
  pattern            층 순서, F = full attention, L = 선형(순환) 층
  leading_linear     첫 full 층 앞의 선형 층 수. 0이어야 정의 2.3의 꼴(우리 읽기, `04` C11)
  a                  full 층 뒤에 오는 선형 층 수 a_1, ..., a_k. 정리 B.2의 증명은 a_1 <= 1을 쓴다
  hops_by_construction  우리 (L+1)층 구성이 푸는 도약 수 k - 1 (복사 1층 + 조회 k - 1층)
  state_bits_per_layer  선형 층 하나가 나르는 비트 H_v d_k d_v p (p = 16, bf16 가정). 보조정리 2.2의 H d (d+1) p는 d_k = d_v + 1꼴 가정이라 같은 값이 아니다
  n_star_linear_only 선형 층만의 상태 용량으로 임의 표 조회를 못 푸는 길이 (정리 A.3 꼴 n log2 n > 선형 층 수 x 층당 비트).
                     full 층이 있는 하이브리드에는 그대로 적용되지 않는 참고값이다
"""
import json
import sys
from pathlib import Path

from minimal_impl import counting_threshold_n, covered_by_theorem_1_1, parse_hybrid

P_BITS = 16


def pat(n, full_idx_1based):
    s = set(full_idx_1based)
    return "".join("F" if i + 1 in s else "L" for i in range(n))


CONFIGS = {
    "Qwen3-Next-80B-A3B": dict(repo="Qwen/Qwen3-Next-80B-A3B-Instruct", file="qwen3_next_80b.json",
                               pattern=("LLLF" * 12), Hv=32, dk=128, dv=128, note="full_attention_interval = 4, 48층"),
    "Qwen3.5-9B": dict(repo="Qwen/Qwen3.5-9B", file="qwen3_5_9b.json",
                       pattern=("LLLF" * 8), Hv=32, dk=128, dv=128, note="text_config, 32층"),
    "Qwen3.5-27B": dict(repo="Qwen/Qwen3.5-27B", file="qwen3_5_27b.json",
                        pattern=("LLLF" * 16), Hv=48, dk=128, dv=128, note="text_config, 64층"),
    "Olmo-Hybrid-7B": dict(repo="allenai/Olmo-Hybrid-7B", file="olmo_hybrid_7b.json",
                           pattern=("LLLF" * 8), Hv=30, dk=96, dv=192, note="linear_allow_neg_eigval = true"),
    "Kimi-Linear-48B-A3B": dict(repo="moonshotai/Kimi-Linear-48B-A3B-Instruct", file="kimi_linear_48b.json",
                                pattern=pat(27, [4, 8, 12, 16, 20, 24, 27]), Hv=32, dk=128, dv=128,
                                note="KDA(채널별 감쇠) 층 20 + MLA 층 7, 마지막 층이 full"),
}


def row(name, c):
    p = c["pattern"]
    k, a, lead = parse_hybrid(p)
    n_lin = p.count("L")
    cov = covered_by_theorem_1_1(p, k + 1)  # 정리가 막는 가장 작은 도약 수 L = k + 1
    bits = c["Hv"] * c["dk"] * c["dv"] * P_BITS
    return dict(model=name, repo=c["repo"], pattern=p, n_layers=len(p), full_layers=k, linear_layers=n_lin,
                leading_linear=lead, literal_def_2_3=cov["literal_def_2_3"], a_first=a[0], a_max=max(a),
                a_le_1_first=a[0] <= 1, hops_by_construction=k - 1, theorem_blocks_hops_from=k + 1,
                state_bits_per_layer=bits, n_star_linear_only=counting_threshold_n(n_lin * bits))


def results():
    return [row(n, c) for n, c in CONFIGS.items()]


def _pattern_from_json(t):
    if "linear_attn_config" in t:
        la = t["linear_attn_config"]
        return pat(t["num_hidden_layers"], la["full_attn_layers"])
    if "layer_types" in t:
        return "".join("F" if x == "full_attention" else "L" for x in t["layer_types"])
    n, iv = t["num_hidden_layers"], t["full_attention_interval"]  # layer_types가 없는 Qwen3-Next
    return "".join("F" if (i + 1) % iv == 0 else "L" for i in range(n))


def verify(data_dir):
    bad = []
    for name, c in CONFIGS.items():
        p = Path(data_dir) / c["file"]
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        t = j.get("text_config", j)
        if _pattern_from_json(t) != c["pattern"]:
            bad.append((name, "pattern"))
        if "linear_attn_config" in t:
            h, dk, dv = t["linear_attn_config"]["num_heads"], t["linear_attn_config"]["head_dim"], t["linear_attn_config"]["head_dim"]
        else:
            h, dk, dv = t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]
        if (h, dk, dv) != (c["Hv"], c["dk"], c["dv"]):
            bad.append((name, "dims", h, dk, dv))
    return bad


def main():
    here = Path(__file__).resolve().parent
    if "--verify" in sys.argv:
        bad = verify(here.parent / "data")
        print("mismatch:", bad)
        sys.exit(1 if bad else 0)
    res = results()
    (here / "hybrid_config_table_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("| 모델 | 층 (선형 + full) | 앞쪽 선형 층 | 정의 2.3 꼴 | a_1 | 구성의 도약 수 | 정리가 막는 도약 | 선형 층당 비트 | n* (선형 층만) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in res:
        print(f"| {r['model']} | {r['n_layers']} ({r['linear_layers']} + {r['full_layers']}) | {r['leading_linear']} | "
              f"{'예' if r['literal_def_2_3'] else '아니오'} | {r['a_first']} | {r['hops_by_construction']} | >= {r['theorem_blocks_hops_from']} | "
              f"{r['state_bits_per_layer']:,} | {r['n_star_linear_only']:,} |")


if __name__ == "__main__":
    main()
