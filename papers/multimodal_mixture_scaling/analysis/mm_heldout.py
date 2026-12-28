"""남겨 둔 3런(표 10) 예측: 우리 적합, 구성요소 제거, 다중 최적해, CPT 토큰 규약 두 가지. 논문 수치 재계산 포함. 결과: mm_heldout_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L
df = L.load(); fitdf = df[df.split == "fit"]; hdf = df[df.split == "heldout"]
rows = L.points(fitdf); P = L.pack(rows)
res = json.load(open(os.path.join(os.path.dirname(__file__), "mm_fit_main_results.json")))
out = {}
# 논문 표 10 재계산
obs = np.array([2.4264, 6.4240, 5.2589, 2.7840, 6.2183, 5.0230, 2.5897, 6.4872, 5.3068])
pred = np.array([2.4874, 6.4185, 5.1470, 2.5967, 6.2249, 5.0178, 2.5627, 6.5974, 5.3016])
rel = (pred - obs) / obs
Ep = np.array([1.91, 5.67, 4.365] * 3)
out["paper_table10"] = {
    "rel_err_pct": (100 * rel).round(2).tolist(),
    "pearson_all9": float(np.corrcoef(obs, pred)[0, 1]),
    "pearson_within_modality": {m: float(np.corrcoef(obs[i::3], pred[i::3])[0, 1]) for i, m in enumerate(L.MODS)},
    "n_within_1.1pct": int((np.abs(rel) <= 0.011).sum()), "n_within_2.6pct": int((np.abs(rel) <= 0.026).sum()),
    "err_over_reducible_pct": (100 * (pred - obs) / (obs - Ep)).round(1).tolist(),
    "mean_abs_err_over_reducible_pct": float(np.mean(np.abs((pred - obs) / (obs - Ep))) * 100),
    "naive_mean_per_modality_rel_err_pct": None,
}
# 단순 기준선: 모달리티별 가장 큰 모델(8.3B) 최대 토큰의 혼합 런 평균 손실을 그대로 예측(규모 외삽 없는 비교용 참고값)
hp = lambda extra: L.pack(L.points(hdf, extra_text=extra))
H = {}
def evalset(th, drops, extra, label):
    rowsH = L.points(hdf, extra_text=extra); PH = L.pack(rowsH)
    p = np.exp(L.predict_log(th, PH, drops)); o = np.exp(PH["y"])
    # run/mod 순서: 스크래치, CPT(10/20/20), CPT(40/5/5) 순으로 data 파일 순서를 따름
    return [(rowsH[i]["exp"], L.MODS[rowsH[i]["m"]], float(o[i]), float(p[i]), float((p[i] - o[i]) / o[i])) for i in range(len(rowsH))]
th_full = np.array([res["full"]["theta"][k] for k in L.NAMES])
variants = {"full": ((), th_full)}
for nm, d in [("no_transfer", ("transfer",)), ("no_capacity", ("capacity",)), ("no_repetition", ("repetition",)),
              ("chinchilla_only", ("transfer", "capacity", "repetition"))]:
    variants[nm] = (d, np.array([res["ablations"][nm if nm != "chinchilla_only" else "no_transfer_no_capacity_no_rep"]["theta"][k] for k in L.NAMES]))
for i, o_ in enumerate(res["near_optima"]):
    variants[f"near_optimum_{i+1}"] = ((), np.array([o_["theta"][k] for k in L.NAMES]))
variants["paper_coeff_A_B_from_unimodal"] = ((), np.array([res["paper_coeffs_start"]["theta"][k] for k in L.NAMES]))
variants["from_paper_start_refit"] = ((), np.array([res["from_paper_start_full_refit"]["theta"][k] for k in L.NAMES]))
for extra in (0.0, 100.0):
    tag = "cpt_text_total" if extra else "cpt_phase_only"
    out[tag] = {}
    for nm, (d, th) in variants.items():
        r = evalset(th, d, extra, nm)
        rel = np.array([x[4] for x in r])
        out[tag][nm] = {"rows": r, "max_abs_rel_pct": float(100 * np.abs(rel).max()), "mean_abs_rel_pct": float(100 * np.abs(rel).mean()),
                        "n_within_2.6": int((np.abs(rel) <= 0.026).sum()), "n_within_1.1": int((np.abs(rel) <= 0.011).sum())}
        print(tag, f"{nm:30s} max {out[tag][nm]['max_abs_rel_pct']:.2f}% mean {out[tag][nm]['mean_abs_rel_pct']:.2f}% within2.6 {out[tag][nm]['n_within_2.6']} within1.1 {out[tag][nm]['n_within_1.1']}")
# 최선 선택 지점별 일람
for tag in ("cpt_phase_only", "cpt_text_total"):
    print(tag, "full rows")
    for x in out[tag]["full"]["rows"]: print("  ", x[0][:42], x[1], round(x[2], 4), round(x[3], 4), f"{100*x[4]:+.2f}%")
# 외삽 거리
out["extrapolation_distance"] = {"N_ratio_scratch": 12600 / 8273.4, "tokens_ratio_scratch_total": 200 / 150, "text_tokens_scratch_vs_max_fit_text(100B)": 185 / 100,
                                 "N_ratio_cpt": 1.0}
json.dump(out, open(os.path.join(os.path.dirname(__file__), "mm_heldout_results.json"), "w"), indent=1)
print(out["paper_table10"])
