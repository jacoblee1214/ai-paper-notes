"""R1: 병합과 해제를 N번 반복했을 때 W0의 복원 오차를 저장 정밀도(float64, float32, float16, bfloat16)별로 잰다.

행렬 W0 (256 x 256, N(0, 1)), 어댑터 ΔW = 1% x N(0, 1) 크기(노름 비 약 1%)와 10% 변형. 학습 없음, 무작위 텐서, CPU.
한 주기 = 병합 W <- W + ΔW 후 해제 W <- W - ΔW. 저장 정밀도에서 주기마다 반올림이 두 번 생긴다.
 - exact_delta  : ΔW는 float64로 정확히 들고 합만 저장 정밀도로 반올림(정밀도의 한계를 보는 낙관적 경우)
 - stored_delta : ΔW도 저장 정밀도로 반올림해 두고 저장 정밀도 산술로 더하고 뺌(공식 코드가 weight.data에 제자리 가감하는 경우와 같은 형태)
 - same 대 rotate : 같은 어댑터로 N번, 또는 서로 다른 어댑터 8개를 돌려 가며(과제 전환) N번
결과: r1_merge_cycles_results.json. 실행: python r1_merge_cycles.py (torch)
"""
import json
from pathlib import Path

import torch

HERE = Path(__file__).parent
DT = torch.float64
D = 256
NS = (1, 2, 5, 10, 100, 1000)
DTYPES = {"float64": torch.float64, "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
EPS_MACHINE = {"float64": 2.0**-52, "float32": 2.0**-23, "float16": 2.0**-10, "bfloat16": 2.0**-7}


def run(W0, adapters, dtype, stored_delta, n_cycles, rotate):
    """반환: {N: (상대 Frobenius 오차, 최대 원소 오차 / (|W0| 최대 x 기계 엡실론))}. W0는 저장 정밀도 값으로 먼저 반올림."""
    W0q = W0.to(dtype)
    ref = W0q.to(DT)
    W = W0q.clone()
    out = {}
    K = len(adapters)
    deltas = [a.to(dtype) if stored_delta else a for a in adapters]
    for n in range(1, n_cycles + 1):
        d = deltas[(n - 1) % K] if rotate else deltas[0]
        if stored_delta:
            W = W + d
            W = W - d
        else:
            W = (W.to(DT) + d).to(dtype)
            W = (W.to(DT) - d).to(dtype)
        if n in NS:
            e = W.to(DT) - ref
            out[n] = (float(e.norm() / ref.norm()), float(e.abs().max()))
    return out


def main():
    g = torch.Generator().manual_seed(21)
    W0 = torch.randn(D, D, generator=g, dtype=DT)
    res = {"setup": {"d": D, "Ns": list(NS), "delta_rel_norm_list": [0.01, 0.1], "adapters_rotated": 8}}
    for rel in (0.01, 0.1):
        adapters = []
        for k in range(8):
            dW = torch.randn(D, D, generator=torch.Generator().manual_seed(100 + k), dtype=DT)
            adapters.append(dW * (rel * W0.norm() / dW.norm()))
        block = {}
        for name, dt in DTYPES.items():
            row = {}
            for mode in ("exact_delta", "stored_delta"):
                for rot in (False, True):
                    r = run(W0, adapters, dt, mode == "stored_delta", max(NS), rot)
                    row[f"{mode}|{'rotate8' if rot else 'same'}"] = {str(n): {"rel_fro_err": v[0], "max_abs_elem_err": v[1]} for n, v in r.items()}
            row["machine_eps"] = EPS_MACHINE[name]
            row["quantization_rel_error_of_W0_itself"] = float((W0.to(dt).to(DT) - W0).norm() / W0.norm())     # 저장 정밀도로 W0를 한 번 반올림한 상대 오차(비교 기준)
            block[name] = row
        res[f"delta_rel={rel}"] = block
    # 같은 어댑터 반복이 고정점으로 수렴하는가: 주기 1, 2, 10, 1000 오차가 같은지 확인하는 요약
    summ = {}
    for rel in (0.01, 0.1):
        for name in ("float32", "float16", "bfloat16"):
            for key in ("exact_delta|same", "stored_delta|same", "exact_delta|rotate8", "stored_delta|rotate8"):
                v = res[f"delta_rel={rel}"][name][key]
                summ[f"rel={rel}|{name}|{key}"] = {"N=1": v["1"]["rel_fro_err"], "N=10": v["10"]["rel_fro_err"], "N=1000": v["1000"]["rel_fro_err"], "growth_1000_over_1": v["1000"]["rel_fro_err"] / max(v["1"]["rel_fro_err"], 1e-300)}
    res["summary"] = summ
    (HERE / "r1_merge_cycles_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summ.items():
        if "rel=0.01" in k:
            print(k, {a: f"{b:.3g}" for a, b in v.items()})


if __name__ == "__main__":
    main()
