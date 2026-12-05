"""논문 그림 2(학습 곡선, 래스터 이미지)를 색으로 읽어 ECHO-GRPO 차이를 근사 복원한다.
입력: ../.scratch/fig2.png (원문 PDF 6쪽에서 pymupdf로 꺼낸 이미지, 커밋하지 않음). 출력: digitize_fig2_results.json.
정밀도: 눈금 픽셀 보정, 약 +-0.3-0.8 pp. 한 선이 주석 상자 뒤에 가려진 단계는 제외한다(n_points 가 26보다 작음).
실행: python3 -I digitize_fig2.py   (저장소 루트에서 tools/memguard.sh 1024 로 감싼다)
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
im = np.array(Image.open(HERE.parent / ".scratch" / "fig2.png").convert("RGB")).astype(int)

# 패널: (이름, 축 x0, 눈금 [(픽셀 y, 값)], y 범위)
X0 = {"val100": 158.0, "ITD": 743.0, "TBLite": 1328.0}
PX_PER_STEP = (523.5 - 158.0) / 400.0
PANELS = {
    ("Qwen3-8B", "val100"): ([(100.0, 60), (231.5, 40)], (30, 284)),
    ("Qwen3-8B", "ITD"): ([(128.0, 15), (215.0, 10)], (30, 284)),
    ("Qwen3-8B", "TBLite"): ([(81.0, 15), (163.5, 10), (246.0, 5)], (30, 284)),
    ("Qwen3-14B", "val100"): ([(421.5, 60), (543.5, 40)], (340, 586)),
    ("Qwen3-14B", "ITD"): ([(353.5, 20), (466.5, 15), (579.0, 10)], (340, 586)),
    ("Qwen3-14B", "TBLite"): ([(427.0, 15), (515.5, 10)], (340, 586)),
}


PINK = (219, 39, 119)
TEAL = (0, 150, 136)


def color_mask(a, target, tol=0):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    if target == PINK:
        return (r > 170) & (g < 110) & (b > 70) & (b < 170)
    return (r < 100) & (g > 100) & (b > 90) & (np.abs(g - b) < 50)




def y_at(mask, x, ylo, yhi):
    cols = mask[ylo:yhi, max(x - 1, 0) : x + 2]
    ys = np.where(cols.any(axis=1))[0]
    return None if len(ys) == 0 else float(np.median(ys) + ylo)


out = {}
for (model, ds), (ticks, (ylo, yhi)) in PANELS.items():
    (y1, v1), (y2, v2) = ticks[0], ticks[-1]
    to_val = lambda y: v1 + (y - y1) * (v2 - v1) / (y2 - y1)
    pm, tm = color_mask(im, PINK), color_mask(im, TEAL)
    steps, echo, grpo = [], [], []
    for s in range(0, 501, 20):
        x = int(round(X0[ds] + s * PX_PER_STEP))
        x = min(x, int(X0[ds] + 500 * PX_PER_STEP) - 2) if s == 500 else x
        yp, yt = y_at(pm, x, ylo, yhi), y_at(tm, x, ylo, yhi)
        if yp is None and yt is None:
            continue
        # 한 선이 주석 상자나 다른 선 뒤에 가려진 점은 값을 알 수 없어 제외한다(0 차이로 두지 않는다)
        if yp is None or yt is None:
            continue
        steps.append(s); echo.append(round(to_val(yp), 2)); grpo.append(round(to_val(yt), 2))
    d = np.array(echo) - np.array(grpo)
    sc = int((np.diff(np.sign(np.where(np.abs(d) < 0.3, 0, d))) != 0).sum())
    out[f"{model}|{ds}"] = {
        "steps": steps, "echo": echo, "grpo": grpo,
        "n_points": len(steps),
        "frac_echo_above_0.3pp": round(float((d > 0.3).mean()), 3),
        "frac_grpo_above_0.3pp": round(float((d < -0.3).mean()), 3),
        "mean_diff_pp": round(float(d.mean()), 2),
        "final_diff_pp": round(float(d[-1]), 2),
        "max_step_to_step_jump_grpo_pp": round(float(np.abs(np.diff(grpo)).max()), 2),
        "max_step_to_step_jump_echo_pp": round(float(np.abs(np.diff(echo)).max()), 2),
        "argmax_step_grpo": steps[int(np.argmax(grpo))], "argmax_step_echo": steps[int(np.argmax(echo))],
        "last_value_grpo": grpo[-1], "last_value_echo": echo[-1],
        "peak_grpo": max(grpo), "peak_echo": max(echo),
    }
(HERE / "digitize_fig2_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k, v in out.items():
    print(k, v["n_points"], "ECHO>GRPO", v["frac_echo_above_0.3pp"], "GRPO>ECHO", v["frac_grpo_above_0.3pp"],
          "mean", v["mean_diff_pp"], "final", v["final_diff_pp"], "peak(G,E)", v["peak_grpo"], v["peak_echo"], "last(G,E)", v["last_value_grpo"], v["last_value_echo"])
