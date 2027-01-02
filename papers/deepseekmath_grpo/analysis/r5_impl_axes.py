"""R5: 공개 GRPO 구현(verl, TRL)의 이점 계산을 정적으로 읽은 결과를 수치로 받쳐 주는 작은 계산.

정적으로 읽은 파일(실행하지 않음, 2027-01-02, 기본 브랜치 main):
  verl  volcengine/verl   커밋 5444681aca83  verl/trainer/ppo/core_algos.py (compute_grpo_outcome_advantage, agg_loss, kl_penalty), verl/trainer/config/actor/actor.yaml, ppo_trainer.yaml
  TRL   huggingface/trl   커밋 860d4b94986b  trl/trainer/grpo_trainer.py (이점: 약 2795-2871행, 손실: _compute_loss), grpo_config.py, utils.py(nanstd)
이 스크립트는 구현의 선택(표본 표준편차 ddof = 1, 분모의 epsilon, 단일 표본 그룹)이 이진 보상에서 이점과 기대 기울기 배율에 주는 크기를 정확히 계산한다.
학습·표본 추출 없음. 결과: r5_impl_axes_results.json. 실행: python r5_impl_axes.py (torch, minimal_impl과 같은 폴더)
"""
import json
import math
from pathlib import Path

import torch

import minimal_impl as m

torch.set_default_dtype(torch.float64)
HERE = Path(__file__).parent


def advantages(G, K, ddof, eps):
    """K개 정답(보상 1), G - K개 오답(0)인 그룹의 (A+, A-), 구현과 같은 식 (r - mean) / (std + eps)."""
    r = torch.tensor([1.0] * K + [0.0] * (G - K))
    mean = r.mean()
    std = r.std(correction=ddof) if G > 1 else torch.tensor(1.0)
    return float((1 - mean) / (std + eps)), float((0 - mean) / (std + eps))


def main():
    out = {"sources": {"verl": "volcengine/verl@5444681aca8382dab4839aa9dfced1d44dcd6893", "trl": "huggingface/trl@860d4b94986bbcdbf95608f856a6918f2321bf66"}}
    # 1. epsilon과 ddof가 이점 값에 주는 상대 변화 (이진 보상, K = 1..G-1)
    rel = {}
    for G in (4, 8, 16, 64):
        row = {}
        for name, ddof, eps in (("paper_pop_std_no_eps", 0, 0.0), ("verl_ddof1_eps1e-6", 1, 1e-6), ("trl_ddof1_eps1e-4", 1, 1e-4)):
            vals = [advantages(G, K, ddof, eps) for K in range(1, G)]
            row[name] = {"A+_at_K=1": vals[0][0], "A-_at_K=G-1": vals[-1][1]}
        # ddof 1 / ddof 0 배율 = sqrt((G-1)/G) (eps 없이), 그리고 eps의 최대 상대 영향
        ratio = []
        eps_rel = {"verl": 0.0, "trl": 0.0}
        for K in range(1, G):
            a_pop = advantages(G, K, 0, 0.0)[0]
            a1 = advantages(G, K, 1, 0.0)[0]
            ratio.append(a1 / a_pop)
            for nm, e in (("verl", 1e-6), ("trl", 1e-4)):
                ae = advantages(G, K, 1, e)[0]
                eps_rel[nm] = max(eps_rel[nm], abs(ae - a1) / abs(a1))
        row["ddof1_over_pop_ratio_all_K"] = {"min": min(ratio), "max": max(ratio), "sqrt((G-1)/G)": math.sqrt((G - 1) / G)}
        row["eps_max_relative_change_of_A+_vs_ddof1_no_eps"] = eps_rel
        rel[f"G={G}"] = row
    out["advantage_values"] = rel

    # 2. 기대 기울기 배율 c(p, G): 논문(모집단 std) 대 구현(표본 std, ddof 1). 03 §2.2의 닫힌 식.
    ps = torch.tensor([0.05, 0.2, 0.5, 0.8, 0.95])
    c = {}
    for G in (8, 64):
        c0 = m.grpo_scale_factor(ps, G, ddof=0)
        c1 = m.grpo_scale_factor(ps, G, ddof=1)
        c[f"G={G}"] = {"p": ps.tolist(), "c_pop": c0.tolist(), "c_ddof1": c1.tolist(), "ratio": (c1 / c0).tolist(), "c_mean_only": (G - 1) / G}
    out["scale_factor"] = c

    # 3. verl의 단일 표본 그룹(mean = 0, std = 1): 이점이 보상 그 자체(기준선 없음). 기대 기울기 배율은 1(참 기울기), 기준선이 없어 분산이 큼.
    #    G = 1일 때 GRPO의 이점은 0이 되어야 하지만 verl은 보상을 그대로 준다. 기대 기울기 E[r grad log pi] = grad p (배율 1)인 것을 이진 보상에서 확인.
    out["verl_singleton_group"] = {"advantage_of_correct": 1.0, "advantage_of_wrong": 0.0, "expected_scale_over_true_gradient": 1.0,
                                   "paper_formula_for_G1": "표준편차 0이라 이점 0 (기준선 = 자기 자신)"}
    # 4. 같은 그룹 (모두 같은 보상): 두 구현 모두 이점 0 (verl: (r - mean)/(0 + 1e-6) = 0, TRL: 0 / (0 + 1e-4) = 0)
    out["constant_group"] = {"verl": advantages(4, 4, 1, 1e-6)[0], "trl": advantages(4, 4, 1, 1e-4)[0]}
    (HERE / "r5_impl_axes_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for G, row in rel.items():
        print(G, row["ddof1_over_pop_ratio_all_K"], row["eps_max_relative_change_of_A+_vs_ddof1_no_eps"])
    print(json.dumps(c))


if __name__ == "__main__":
    main()
