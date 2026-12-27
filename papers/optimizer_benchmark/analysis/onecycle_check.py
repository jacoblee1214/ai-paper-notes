"""공식 코드의 스케줄러 호출(main.py 361-375행)과 같은 인자로 torch OneCycleLR을 돌려 곡선 모양만 본다(학습 없음).
확인할 것: (1) 최종 학습률 = 0.01 x 최대(final_div_factor 기본 1), (2) 워밍업 모양이 선형인가 코사인인가.
실행: python analysis/onecycle_check.py (torch가 있는 환경) -> analysis/onecycle_check_results.json"""
import json, math
from pathlib import Path
import torch

T, W, LR = 128000, 2000, 1e-3
out = {}
for strat in ("cos", "linear"):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=LR)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR], total_steps=T, pct_start=W / T, anneal_strategy=strat,
                                              cycle_momentum=False, div_factor=1e2, final_div_factor=1)
    lrs = []
    for _ in range(T):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sch.step()
    lrs = [x / LR for x in lrs]
    warm_lin = lambda s: s / (W - 1) * (1 - 0.01) + 0.01  # 선형 워밍업(0.01 -> 1, 끝 W-1)
    out[strat] = {
        "lr_ratio_at": {str(s): round(lrs[s], 5) for s in (0, 500, 1000, 1500, 1998, 1999, 2000, 64000, T - 1)},
        "linear_warmup_would_be_at_500_1000_1500": [round(warm_lin(s), 5) for s in (500, 1000, 1500)],
        "peak_step": int(max(range(T), key=lambda i: lrs[i])), "peak": round(max(lrs), 5), "final": round(lrs[-1], 5),
    }
Path(__file__).with_name("onecycle_check_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
