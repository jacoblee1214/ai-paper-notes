"""R1 (1/2): 64M(은닉 512)의 `adamw_ws` 열 개 파일에서 유효 학습률 η_eff(t)와 갱신 크기 U를 읽는다.

입력: `data/hf/adamw_ws/512_{7..16}.csv` (공개 LR-Transfer-Trajectory, CC BY 4.0, 합 451 MB, gitignore).
각 행은 100스텝마다 하나이고 `update_norms_json` = ‖w_{t+1} − w_t‖, `weight_norms_json` = ‖w_t‖ (행렬별), `learning_rate` 열은 배율(워밍업 1000스텝 뒤 1). 머리글은 13칸, 데이터 행은 14칸이라 열을 위치(10, 12, 13)로 읽는다.
  - 근사 η_eff = ‖Δw‖ / ‖w_t‖ (식 4를 반지름 방향 변화 무시로 근사). 코드의 `approximate_elr`와 같은 꼴(η‖u‖/‖w‖ 대신 실현된 갱신 노름 사용).
  - 정확값 η_eff² = (‖Δw‖² − δ²) / (a (a + δ)), a = ‖w_t‖, δ = ‖w_{t+1}‖ − a. ‖ŵ_{t+1} − ŵ_t‖²를 노름만으로 쓴 항등식이다.
    δ는 한 스텝의 노름 변화인데 로그가 100스텝마다라서 인접 로그 사이의 평균 변화율(노름 차 / 100)로 대신한다(근사).
  - 평균은 wte, lm_head를 뺀 행렬들의 산술평균(코드 `parameter_average`와 같다).
  - U 추정(간접) = ‖Δw‖ / η_t, 직접 = `optimizer_norms_json`(k ≥ 11 파일에만 값이 있음) (η_t = 2^-k × 배율). 가중치 감쇠 항 λ‖w‖이 섞여 있어 U의 상한에 가깝다(λ = 0.1, 감쇠 항은 η λ ‖w‖).
출력: `data/derived_eta_eff.json`(gitignore, 전체 시계열)과 `r1_eta_eff_results.json`(요약).
메모리: 한 파일씩 스트리밍. 실행: OMP_NUM_THREADS=1 python3 r1_eta_eff.py   (analysis/ 폴더에서)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LAM = 0.1


def skip(name):
    parts = name.split(".")
    return "wte" in parts or "lm_head" in parts


def parse(k):
    steps, mult, upd, wn, opt, cor = [], [], [], [], [], []
    names = None
    skipped = []
    with open(DATA / "hf" / "adamw_ws" / f"512_{k}.csv", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        # 머리글보다 데이터 행이 한 칸 많아(val_loss 뒤) 4번째 이후 열은 머리글 위치 + 1에서 읽는다.
        ci = {n: h.index(n) + 1 for n in ("learning_rate", "update_norms_json", "weight_norms_json")}
        co = h.index("optimizer_norms_json") + 1 if "optimizer_norms_json" in h else None
        cc = h.index("correlations_json") + 1 if "correlations_json" in h else None
        for row in r:
            if len(row) < len(h) + 1 or not row[ci["update_norms_json"]]:
                continue
            u = json.loads(row[ci["update_norms_json"]])
            w = json.loads(row[ci["weight_norms_json"]])
            o = json.loads(row[co]) if co and row[co] else {}
            cr = json.loads(row[cc]) if cc and row[cc] else {}
            if names is None:
                names = sorted(n for n in u if not skip(n))
            if any(n not in u or n not in w for n in names):
                skipped.append(int(row[0]))  # 일부 행은 행렬 키가 빠져 있어 건너뛴다
                continue
            steps.append(int(row[0]))
            mult.append(float(row[ci["learning_rate"]]))
            upd.append([u[n] for n in names])
            wn.append([w[n] for n in names])
            opt.append([o.get(n, np.nan) for n in names])
            cor.append([cr.get(n, np.nan) for n in names])
    return np.array(steps), np.array(mult), np.array(upd), np.array(wn), names, skipped, np.array(opt), np.array(cor)


def main():
    series, summary = {}, {}
    for k in range(7, 17):
        steps, mult, d, a, names, skipped, o, cr = parse(k)
        eta = 2.0 ** -k * mult
        approx = (d / a).mean(1)
        # 노름 변화율 δ: 다음 로그와의 차 / 간격
        delta = np.zeros_like(a)
        delta[:-1] = (a[1:] - a[:-1]) / (steps[1:] - steps[:-1])[:, None]
        delta[-1] = delta[-2]
        ex2 = (d ** 2 - delta ** 2) / (a * (a + delta))
        exact = np.sqrt(np.clip(ex2, 0, None)).mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            u_est = np.where(eta[:, None] > 0, d / eta[:, None], np.nan)
        numel = np.array([512 * 512 if ("attn" in n) else 512 * 2048 for n in names], float)
        c = u_est / np.sqrt(numel)
        has_o = bool(np.isfinite(o).any())
        c_dir = (o / np.sqrt(numel)).mean(1) if has_o else None
        series[k] = {"U_direct_over_sqrtnumel_mean": None if c_dir is None else c_dir.tolist(),
                     "corr_mean": (np.nanmean(cr, 1).tolist() if has_o else None), "steps": steps.tolist(), "mult": mult.tolist(), "eta_approx": approx.tolist(), "eta_exact": exact.tolist(),
                     "weight_norm_mean": a.mean(1).tolist(), "U_over_sqrtnumel_mean": np.nanmean(c, 1).tolist()}
        i1 = int(np.searchsorted(steps, 1000))
        summary[k] = {"log2_eta_peak": -k, "n_logged": int(len(steps)), "rows_skipped_missing_keys": skipped[:20], "n_rows_skipped": len(skipped), "n_matrices": len(names),
                      "eta_approx_at": {str(s): float(approx[int(np.searchsorted(steps, s))]) for s in (100, 1000, 5000, 20000, 100000, 200000 - 100)},
                      "eta_exact_at": {str(s): float(exact[int(np.searchsorted(steps, s))]) for s in (100, 1000, 5000, 20000, 100000, 200000 - 100)},
                      "exact_over_approx_median": float(np.median(exact[1:-1] / approx[1:-1])),
                      "U_over_sqrtnumel_at_1000": float(np.nanmean(c[i1])),
                      "U_direct_over_sqrtnumel_at": None if c_dir is None else {str(s): float(c_dir[int(np.searchsorted(steps, s))]) for s in (1000, 5000, 20000, 100000)},
                      "corr_mean_at": None if not has_o else {str(s): float(np.nanmean(cr[int(np.searchsorted(steps, s))])) for s in (1000, 5000, 20000, 100000)}, "U_over_sqrtnumel_median_t>=1000": float(np.nanmedian(np.nanmean(c[i1:], 1))),
                      "weight_norm_at": {str(s): float(a[int(np.searchsorted(steps, s))].mean()) for s in (100, 1000, 5000, 20000, 100000, 199900)}}
        print(k, "approx@5000 %.3e exact/approx %.4f c@1000 %.3f" % (summary[k]["eta_approx_at"]["5000"], summary[k]["exact_over_approx_median"], summary[k]["U_over_sqrtnumel_at_1000"]))
    (DATA / "derived_eta_eff.json").write_text(json.dumps(series))
    (HERE / "r1_eta_eff_results.json").write_text(json.dumps({"names_excluded": ["wte", "lm_head"], "runs": summary}, indent=1))


if __name__ == "__main__":
    main()
