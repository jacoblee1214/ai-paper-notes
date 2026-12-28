"""R5: 논문 그림 3(기술 태그별 막대: 전체 학습 빈도 기준선, 0-shot SeViLA, 미세조정 SeViLA)을 래스터에서 읽는다.
paper/paper.pdf 10쪽을 pdftoppm(400 dpi)으로 잘라 막대 윗면의 픽셀 행을 값으로 바꾼다. 읽은 값은 그림에서 읽은 값(오차 약 0.01)이며 논문 표 값이 아니다.
눈금: 아래 축선 = 0, 점선(무작위 1/3) = 0.3333으로 보정하고 위 축선이 1.0에 닿는지로 검산한다.
입력: paper/paper.pdf (공개 저장소에는 PDF가 없다. arXiv 2305.13786의 원문을 받아 둔다). 출력: figure3_read_results.json, pt_checks_results.json(빈도 기준선과 대조)
"""
import json, math, os, subprocess, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TAGS = ["change detection", "event recall", "sequencing", "visual discrimination", "action counting", "event counting", "feature matching",
        "object counting", "pattern breaking", "pattern discovery", "collision", "conservation", "containment", "material", "motion", "occlusion",
        "object attributes", "object permanence", "quantity", "solidity", "spatial relations", "stability", "action recognition", "adversarial action",
        "colour recognition", "distractor action", "distractor object", "general knowledge", "language", "object recognition", "part recognition",
        "place recognition", "state recognition", "task completion"]

with tempfile.TemporaryDirectory() as td:
    subprocess.run(["pdftoppm", "-f", "10", "-l", "10", "-r", "400", "-x", "640", "-y", "1950", "-W", "2250", "-H", "780", "-png",
                    os.path.join(ROOT, "paper", "paper.pdf"), os.path.join(td, "f")], check=True)
    im = np.array(Image.open(os.path.join(td, "f-10.png")).convert("RGB")).astype(int)
H, W, _ = im.shape
white = (im > 235).all(2)
dark = (im < 70).all(2)
sat = (im.max(2) - im.min(2)) > 25            # 색이 있는 막대 화소
# 축선: 아래 프레임(어두운 화소가 가장 많은 행 중 y>300)
rows_dark = dark[:, 60:2100].sum(1)
bottom = int(np.argmax(np.where(np.arange(H) > 300, rows_dark, 0)))
top = int(np.argmax(np.where(np.arange(H) < 60, rows_dark, 0)))
# 무작위 점선 행: 높이 200–320 사이에서 어두운 화소가 많은 행
mid = int(np.argmax(np.where((np.arange(H) > 200) & (np.arange(H) < 320), rows_dark, 0)))
scale = (bottom - mid) / (1 / 3)
val = lambda r: (bottom - r) / scale
calib = {"bottom_row": bottom, "dashed_row": mid, "top_row": top, "top_frame_value_after_calibration": val(top)}
# 열마다 색 화소의 최상단 행(범례 상자와 점선 제외)
legend = (np.arange(H)[:, None] < 125) & (np.arange(W)[None, :] < 770)
colored = sat & ~legend
colored[:top + 3, :] = False
colored[bottom - 2:, :] = False
cols = colored[:, :].any(0)
xs = np.where(cols)[0]
runs = []
start = prev = xs[0]
for x in xs[1:]:
    if x - prev > 6:
        runs.append((start, prev)); start = x
    prev = x
runs.append((start, prev))
res = {"calibration": calib, "n_groups_detected": len(runs), "tags": {}}
if len(runs) != len(TAGS):
    res["error"] = f"탐지된 묶음 {len(runs)}개 != 태그 {len(TAGS)}개"
else:
    for tag, (a, b) in zip(TAGS, runs):
        w = (b - a + 1) / 3
        vals = []
        for k in range(3):
            x0, x1 = int(a + k * w + w * 0.15), int(a + (k + 1) * w - w * 0.15)
            tops = []
            for x in range(x0, x1 + 1):
                ys = np.where(colored[:, x])[0]
                if len(ys):
                    tops.append(ys.min())
            vals.append(round(val(float(np.percentile(tops, 20))), 3))  # 빗금 막대는 윗면에 흰 줄이 끼어 하위 20% 분위를 쓴다
        res["tags"][tag] = {"freq_read": vals[0], "sevila_0shot_read": vals[1], "sevila_ft_read": vals[2]}
# 우리 빈도 기준선(노트북 정의, 검증 분할)과 대조
R = json.load(open(os.path.join(HERE, "pt_checks_results.json")))["D_freq_by_tag"]
diffs, cmp = [], {}
for tag, v in res["tags"].items():
    ours = R[tag]
    d = v["freq_read"] - ours["acc"]
    diffs.append(d)
    # 모델 이득의 단순 판정: 칸 표본 오차(문항 독립 95% 반폭, 질문 군집 반폭이 있으면 그것)
    hw_q = max(ours["halfwidth_naive"], ours["halfwidth_q"] if ours["halfwidth_q"] is not None else ours["halfwidth_key"])  # 군집이 1–2개뿐인 칸의 퇴화한 반폭을 피하려 독립 반폭 이상으로 둔다
    for m in ("sevila_0shot_read", "sevila_ft_read"):
        pass
    cmp[tag] = {"n": ours["n"], "our_freq": round(ours["acc"], 3), "fig_freq": v["freq_read"], "diff_fig_minus_ours": round(d, 3),
                "halfwidth_naive": ours["halfwidth_naive"], "halfwidth_q_or_key": hw_q,
                "gain_0shot_over_freq": round(v["sevila_0shot_read"] - v["freq_read"], 3), "gain_ft_over_freq": round(v["sevila_ft_read"] - v["freq_read"], 3),
                "ft_gain_exceeds_naive_hw": abs(v["sevila_ft_read"] - v["freq_read"]) > ours["halfwidth_naive"],
                "ft_gain_exceeds_cluster_hw": abs(v["sevila_ft_read"] - v["freq_read"]) > hw_q,
                "zero_gain_exceeds_naive_hw": abs(v["sevila_0shot_read"] - v["freq_read"]) > ours["halfwidth_naive"],
                "zero_gain_exceeds_cluster_hw": abs(v["sevila_0shot_read"] - v["freq_read"]) > hw_q}
res["comparison"] = cmp
d = np.array(diffs)
res["freq_read_vs_ours"] = {"mean_diff": float(d.mean()), "mean_abs_diff": float(np.abs(d).mean()), "max_abs_diff": float(np.abs(d).max()),
                            "n_within_0.02": int((np.abs(d) <= 0.02).sum()), "n_tags": len(d)}
def sgn(m, hwk):
    return {"above": sum(1 for v in cmp.values() if v[m] > 0 and v[hwk]), "below": sum(1 for v in cmp.values() if v[m] < 0 and v[hwk]),
            "within": sum(1 for v in cmp.values() if not v[hwk])}
res["direction_vs_freq"] = {"0shot_naive": sgn("gain_0shot_over_freq", "zero_gain_exceeds_naive_hw"), "0shot_cluster": sgn("gain_0shot_over_freq", "zero_gain_exceeds_cluster_hw"),
                            "ft_naive": sgn("gain_ft_over_freq", "ft_gain_exceeds_naive_hw"), "ft_cluster": sgn("gain_ft_over_freq", "ft_gain_exceeds_cluster_hw")}
res["counts"] = {k: int(sum(1 for v in cmp.values() if v[k])) for k in ("ft_gain_exceeds_naive_hw", "ft_gain_exceeds_cluster_hw",
                                                                         "zero_gain_exceeds_naive_hw", "zero_gain_exceeds_cluster_hw")}
res["note"] = "그림에서 읽은 값. 반폭은 pt_checks의 칸별 95% 반폭(문항 독립 또는 질문 군집, 군집이 5개 미만인 칸은 질문-선택지 키 군집). SeViLA 값의 자체 표본 오차와 짝 상관은 모르므로 이득의 표본 오차 판정은 빈도 기준선 쪽 오차만 반영한 근사다."
json.dump(res, open(os.path.join(HERE, "figure3_read_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("calibration", "n_groups_detected", "freq_read_vs_ours", "counts", "direction_vs_freq")}, ensure_ascii=False, indent=1))
for t, c in cmp.items():
    print(t, c["n"], c["our_freq"], c["fig_freq"], c["gain_0shot_over_freq"], c["gain_ft_over_freq"], c["halfwidth_naive"], c["halfwidth_q_or_key"])
