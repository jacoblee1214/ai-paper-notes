"""반복 가치의 모델 비의존 추정: 5B 고유 토큰을 r번 본 런의 손실에 해당하는 고유 토큰 수를 같은 크기 모델의 고유 토큰 곡선(5–25B)에서 보간해 구한다.
phi_hat(r) = (등가 고유 토큰) / 5B. 결과: mm_repeat_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L
df = L.load(); fit = df[df.split == "fit"]
out = {}
for mod, fam_u, fam_r, col, key in [("vision", "text_vision", "text_vision_repetition", "loss_vision", "vision_tokens_B"),
                                    ("audio", "text_audio", "text_audio_repetition", "loss_audio", "audio_tokens_B")]:
    res = {}
    for mdl in L.SCALE_ORDER:
        u = fit[(fit.model == mdl) & (fit.family == fam_u)].sort_values(key)
        r = fit[(fit.model == mdl) & (fit.family == fam_r)].sort_values(key)
        D = u[key].values; y = u[col].values
        mono = bool(np.all(np.diff(y) < 0))
        ph = []
        for _, row in r.iterrows():
            seen = row[key]; loss = row[col]
            # 손실은 D가 클수록 작다: 로그-로그 선형 보간(범위 밖이면 NaN)
            if y.min() <= loss <= y.max():
                lD = np.interp(-loss, -y, np.log(D)) if mono else np.nan
                ph.append(float(np.exp(lD) / 5.0))
            else:
                ph.append(None)
        res[mdl] = {"unique_curve_monotone": mono, "phi_hat_r2_to_r5": ph,
                    "rep5_loss_minus_15B_unique_loss": float(r[r[key] == 25][col].values[0] - u[u[key] == 15][col].values[0]),
                    "rep5_worse_than_15B_unique": bool(r[r[key] == 25][col].values[0] > u[u[key] == 15][col].values[0])}
    out[mod] = res
# 적합된 phi 값(논문 R*)
for mod, R in [("vision", 0.998), ("audio", 1.758)]:
    out[mod]["paper_phi_r2_to_r5"] = [1 + R * (1 - np.exp(-(r - 1) / R)) for r in (2, 3, 4, 5)]
    print(mod, "paper phi", np.round(out[mod]["paper_phi_r2_to_r5"], 3))
    for mdl in L.SCALE_ORDER:
        o = out[mod][mdl]
        print(f"  {mdl:11s} mono={o['unique_curve_monotone']} phi_hat={[None if v is None else round(v,2) for v in o['phi_hat_r2_to_r5']]} rep5-15B={o['rep5_loss_minus_15B_unique_loss']:+.3f}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "mm_repeat_results.json"), "w"), indent=1)
