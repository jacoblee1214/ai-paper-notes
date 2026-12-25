"""그림 5·6의 학습 곡선(figure_curves.json)에서 안정화 주장을 수치로 점검한다.

점검 항목
  S1 그림 5a 출력 노름: 구성별 값, 노름이 커지는 단계
  S2 그림 5b QK-norm 유무의 손실 차이(구간 평균, 10k 단계 블록 부트스트랩)와 스파이크
  S3 그림 5c 드롭아웃 유무의 손실 차이
  S4 그림 6a 7B·34B 곡선, 6b 이미지 생성 없는 7B
  S5 그림 6c 34B 노름 재배치 유무: 스파이크와 손실 수준
  S6 5a의 노름 폭발 단계와 5b·5c 손실 곡선의 같은 단계 값 비교(같은 실행인지 가늠)
각 곡선은 학습 1회입니다(시드 없음). 부트스트랩은 한 곡선 안 시간 변동만 반영하고 실행 간 변동은 반영하지 못합니다.
실행: tools/memguard.sh 1024 python3 -I analysis/stability_curves.py   (BLAS 스레드 1)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "figure_curves.json").read_text())
rng = np.random.default_rng(0)


def arr(name, key):
    v = np.array(C[name][key], float)
    o = np.argsort(v[:, 0], kind="stable")
    return v[o, 0], v[o, 1]


def at(name, key, x):
    xs, ys = arr(name, key)
    return float(np.interp(x, xs, ys))


def smooth(name, key, grid, w):
    xs, ys = arr(name, key)
    return np.array([ys[(xs >= g - w / 2) & (xs <= g + w / 2)].mean() if ((xs >= g - w / 2) & (xs <= g + w / 2)).any() else np.nan for g in grid])


def block_boot(gap, block, n=5000):
    """gap(그리드 값)을 block개씩 묶어 블록 복원추출한 평균의 95% 구간."""
    g = gap[~np.isnan(gap)]
    k = len(g) // block
    bl = g[: k * block].reshape(k, block).mean(1)
    m = [bl[rng.integers(0, k, k)].mean() for _ in range(n)]
    return float(g.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], k


def noise_sd(name, key):
    xs, ys = arr(name, key)
    k = 9
    sm = np.convolve(ys, np.ones(k) / k, mode="same")
    r = (ys - sm)[k:-k]
    return float(r.std())


R = {}

# S1
a = "fig5a_output_norm"
keys = {"w/ QK-norm and dropout": "qk_drop", "w/o dropout": "qk_nodrop", "w/o QK-norm or dropout": "noqk_nodrop"}
s1 = {"values_at_step": {}, "first_step_above": {}}
for k, nm in keys.items():
    s1["values_at_step"][nm] = {str(x): round(at(a, k, x), 2) for x in (2000, 5000, 10000, 15000, 20000, 25000, 30000)}
    xs, ys = arr(a, k)
    s1["first_step_above"][nm] = {str(t): (int(xs[ys > t][0]) if (ys > t).any() else None) for t in (5, 10, 20, 30)}
s1["note"] = "축 상한 35에서 잘림(36.8은 잘린 곡선 끝). 'w/o dropout'은 QK-norm 있고 드롭아웃 없는 실행으로 읽음(범례 세 칸: 둘 다 있음, QK만, 둘 다 없음)."
R["S1_fig5a"] = s1

# S2
b = "fig5b_loss_qknorm"
grid = np.arange(25000, 165001, 250)
sa, sb = smooth(b, "w/o QK-norm", grid, 2000), smooth(b, "w/ QK-norm", grid, 2000)
gap = sa - sb
m, ci, k = block_boot(gap, 40)  # 40*250 = 10k 단계 블록
g2 = (sa - sb)[grid >= 100000]
xs, ys = arr(b, "w/o QK-norm")
sp = int(xs[np.argmax(np.where((xs > 120000), ys, -1))])
R["S2_fig5b"] = {
    "mean_gap_noQK_minus_QK_25k_165k": round(m, 4), "ci95_block_bootstrap": [round(c, 4) for c in ci], "n_blocks": k,
    "mean_gap_100k_165k": round(float(np.nanmean(g2)), 4),
    "mean_gap_by_range": {"25k-100k": round(float(np.nanmean(gap[grid < 100000])), 4), "100k-120k": round(float(np.nanmean(gap[(grid >= 100000) & (grid < 120000)])), 4),
                          "120k-145k": round(float(np.nanmean(gap[(grid >= 120000) & (grid < 145000)])), 4), "145k-165k": round(float(np.nanmean(gap[grid >= 145000])), 4)},
    "last_step_w/o_QK": int(xs[-1]), 
    "spike_step_w/o_QK": sp, "spike_height_w/o_QK": round(float(ys[xs == sp].max()), 3), "level_before_spike": round(at(b, "w/o QK-norm", sp - 5000), 3),
    "raw_noise_sd_noQK": round(noise_sd(b, "w/o QK-norm"), 4), "raw_noise_sd_QK": round(noise_sd(b, "w/ QK-norm"), 4),
    "loss_at_100k": {"w/o QK-norm": round(at(b, "w/o QK-norm", 100000), 3), "w/ QK-norm": round(at(b, "w/ QK-norm", 100000), 3)},
    "twenty_percent_of_epoch_step": round(4.4e12 / 2**23 * 0.2),
    "note": "논문: w/o QK-norm은 학습 한 에폭의 약 20%(7B 환산 약 105k 단계) 뒤 발산. 곡선 끝(166k)까지 손실이 올라가는 발산은 없고, 차이가 100k 이후 0.02-0.04로 서서히 벌어지며 스파이크 한 번(약 152k 단계, +0.06)이 있음(원 잡음 표준편차 0.006-0.007).",
}

# S3
c = "fig5c_loss_dropout"
grid = np.arange(10000, 72001, 250)
sa, sb = smooth(c, "w/ dropout", grid, 2000), smooth(c, "w/o dropout", grid, 2000)
gap = sa - sb
m, ci, k = block_boot(gap, 20)
R["S3_fig5c"] = {
    "mean_gap_dropout_minus_nodropout_10k_72k": round(m, 4), "ci95_block_bootstrap": [round(x, 4) for x in ci], "n_blocks": k,
    "gap_at": {str(x): round(at(c, "w/ dropout", x) - at(c, "w/o dropout", x), 3) for x in (10000, 20000, 40000, 60000, 70000)},
    "last_step": {"w/o dropout": int(arr(c, "w/o dropout")[0][-1]), "w/ dropout": int(arr(c, "w/ dropout")[0][-1])},
    "final_loss": {"w/o dropout": round(at(c, "w/o dropout", 72000), 3), "w/ dropout": round(at(c, "w/ dropout", 72000), 3)},
    "note": "논문: QK-norm 외에 드롭아웃이 있어야 7B가 안정. 곡선은 드롭아웃이 없는 쪽이 72k 단계까지 발산 없이 손실이 더 낮음(10k-60k 단계에서 0.02-0.03 낮음, 72k 근처에서 같아짐). 발산이 보이는 단계는 곡선 안에 없음.",
}

# S4
a6 = "fig6a_loss_7b_34b"
R["S4_fig6"] = {
    "6a_loss_at_step": {str(x): {"7b": round(at(a6, "7b", x), 3), "34b": round(at(a6, "34b", x), 3)} for x in (50000, 100000, 200000, 400000, 600000)},
    "6a_last_step": int(arr(a6, "7b")[0][-1]),
    "6b_no_image_generation": {"last_step": int(arr("fig6b_loss_no_imggen", "7B w/o image generation")[0][-1]),
                               "loss_at": {str(x): round(at("fig6b_loss_no_imggen", "7B w/o image generation", x), 3) for x in (50000, 100000, 200000, 240000)}},
    "6b_note": "6b의 손실 척도(0.92-1.16)가 6a·5b(2.7-3.7)와 달라 같은 손실이 아님(텍스트만 학습한 손실일 가능성, 논문에 설명 없음).",
}

# S5
d = "fig6c_loss_34b_norm_reorder"
out = {}
for k in ("w/o norm reordering", "w/ norm reordering"):
    xs, ys = arr(d, k)
    med = np.array([np.median(ys[max(0, i - 15): i + 16]) for i in range(len(ys))])
    sel = (ys - med > 0.3) & (xs > 1000)
    spikes = []
    last = -10**9
    for i in np.where(sel)[0]:
        if xs[i] - last > 150:
            spikes.append([int(xs[i]), round(float(ys[i]), 2)])
        last = xs[i]
    out[k] = {"last_step": int(xs[-1]), "n_spikes_gt_0.3_over_median": len(spikes), "spikes_(step,loss)": spikes[:8],
              "loss_at": {str(x): round(at(d, k, x), 3) for x in (2000, 3000, 4000, 5000)}}
out["loss_gap_w_minus_wo_at"] = {str(x): round(at(d, "w/ norm reordering", x) - at(d, "w/o norm reordering", x), 3) for x in (2000, 3000, 4000, 5000)}
out["note"] = "논문: '노름 재배치가 있어도 없어도 같은 퍼플렉서티(발산 전까지)'. 그림에서는 재배치가 있는 쪽 손실이 3000-5000 단계에서 약 0.2-0.4 높다. 두 곡선 모두 드롭아웃이 있어 드롭아웃 때문일 수도 있다(캡션)."
R["S5_fig6c"] = out

# S6: 5a의 노름 폭발과 5b/5c 손실 비교
R["S6_cross_panel"] = {
    "norm_blowup_step_qk_nodrop_5a": s1["first_step_above"]["qk_nodrop"]["30"],
    "5c_w/o_dropout_loss_at_that_step": round(at(c, "w/o dropout", s1["first_step_above"]["qk_nodrop"]["30"] or 27000), 3),
    "5b_w/o_QK_loss_at_step_noqk_5a_norm30": round(at(b, "w/o QK-norm", s1["first_step_above"]["noqk_nodrop"]["30"] or 29000), 3),
    "note": "5a에서 노름이 30을 넘는 단계(약 27-29k)에 5b·5c 손실은 아직 정상 범위다. 5a가 5b·5c와 같은 실행인지, 노름이 손실 발산에 얼마나 앞서는지는 그림으로 알 수 없다.",
}

(HERE / "stability_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
