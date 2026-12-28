"""모델 비의존 짝 비교(고정 토큰에서 다른 모달리티를 더했을 때 손실 변화)와 토큰별 손실로 바꾼 재적합. 결과: mm_robust_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L
from math import comb
df = L.load(); fit = df[df.split == "fit"].copy()
out = {}
def get(model, fam, exp):
    r = fit[(fit.model == model) & (fit.family == fam) & (fit.experiment == exp)]
    assert len(r) == 1, (model, fam, exp)
    return r.iloc[0]
def sign_p(k, n):  # 양측 부호 검정 정확 p
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)
pairs = {
 # (설명, 대상 열, 기준 런, 비교 런) : 같은 대상 토큰 수에서 다른 데이터를 더한 효과
 "audio 25B: +75B text (text_audio)":      ("loss_audio",  ("audio_only", "audio-only-25B"), ("text_audio", "text-audio-25Baud")),
 "audio 25B: +25B vision":                 ("loss_audio",  ("audio_only", "audio-only-25B"), ("balanced_audio_vision", "dual-audio-vision-25Baud-25Bvis")),
 "audio 25B: 75 text -> 100 text + 25 vision": ("loss_audio", ("text_audio", "text-audio-25Baud"), ("three_way", "interference-25Bvis-25Baud")),
 "audio 5B: 95 text -> 100 text + 45 vision":  ("loss_audio", ("text_audio", "text-audio-5Baud"), ("three_way", "interference-45Bvis-5Baud")),
 "vision 25B: +75B text":                  ("loss_vision", ("vision_only", "vision-only-25B"), ("text_vision", "text-vision-25Bvis")),
 "vision 25B: +25B audio":                 ("loss_vision", ("vision_only", "vision-only-25B"), ("balanced_audio_vision", "dual-audio-vision-25Baud-25Bvis")),
 "vision 25B: 75 text -> 100 text + 25 audio": ("loss_vision", ("text_vision", "text-vision-25Bvis"), ("three_way", "interference-25Bvis-25Baud")),
 "text 100B: +25B vision +25B audio":      ("loss_text",   ("text_only", "text-only-100B"), ("three_way", "interference-25Bvis-25Baud")),
 "text 100B: +45B vision +5B audio":       ("loss_text",   ("text_only", "text-only-100B"), ("three_way", "interference-45Bvis-5Baud")),
}
out["paired"] = {}
for name, (col, a, b) in pairs.items():
    d = []
    for mdl in L.SCALE_ORDER:
        ra, rb = get(mdl, *a), get(mdl, *b)
        d.append(float((rb[col] - ra[col]) / ra[col] * 100))
    d = np.array(d); k = int((d > 0).sum())
    out["paired"][name] = {"rel_change_pct_by_scale": d.round(2).tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
                           "n_positive": k, "sign_test_p": sign_p(k, 6)}
    print(f"{name:46s} mean {d.mean():+6.2f}%  sd {d.std(ddof=1):5.2f}  +{k}/6 p={sign_p(k,6):.3f}  {d.round(2).tolist()}")
# 토큰별 손실 재정의
fit2 = df.copy()
fit2["loss_vision"] = (fit2["text_to_vision__vision_token_loss"] + fit2["vision_to_text__vision_token_loss"]) / 2
fit2["loss_audio"] = 0.5 * fit2["audio_only__audio_token_loss"] + 0.25 * fit2["audio_text_interleaved__audio_token_loss"] + 0.25 * fit2["text_audio_interleaved__audio_token_loss"]
fit_tok = fit2[fit2.split == "fit"]
rows_t = L.points(fit_tok); Pt = L.pack(rows_t)
u = L.uni_init(rows_t)
t, c, allr = L.fit(Pt, n_start=20, seed=31, th0=u)
m = L.metrics(t, Pt)
out["token_only_refit"] = {**m, "theta": dict(zip(L.NAMES, t.tolist()))}
t_nt, c_nt, _ = L.fit(Pt, drop=("transfer",), n_start=15, seed=32, th0=u)
out["token_only_no_transfer"] = {**L.metrics(t_nt, Pt, ("transfer",))}
res = json.load(open(os.path.join(os.path.dirname(__file__), "mm_fit_main_results.json")))
print("token-only refit rmse", m["rmse_log"], "max", m["max_rel"], "| no_transfer", out["token_only_no_transfer"]["rmse_log"], out["token_only_no_transfer"]["max_rel"])
print("%-10s %9s %9s" % ("", "composite", "token-only"))
for k in L.NAMES: print("%-10s %9.3f %9.3f" % (k, res["full"]["theta"][k], t[L.IDX[k]]))
# 합성 손실과 토큰별 손실의 차이 크기
for col_c, col_t in [("loss_vision", "loss_vision"), ("loss_audio", "loss_audio")]:
    pass
d_v = (df["loss_vision"] - fit2["loss_vision"]); d_a = (df["loss_audio"] - fit2["loss_audio"])
# 해당 모달리티를 학습한 런만
trainv = df.vision_tokens_B > 0; traina = df.audio_tokens_B > 0
out["composite_minus_token"] = {"vision_mean_gap": float(d_v[trainv & (df.split=='fit')].mean()), "vision_range": [float(d_v[trainv].min()), float(d_v[trainv].max())],
                                "audio_mean_gap": float(d_a[traina & (df.split=='fit')].mean()), "audio_range": [float(d_a[traina].min()), float(d_a[traina].max())]}
print(out["composite_minus_token"])
json.dump(out, open(os.path.join(os.path.dirname(__file__), "mm_robust_results.json"), "w"), indent=1)
