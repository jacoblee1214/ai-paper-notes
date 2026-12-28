"""외삽·교차검증 재현(표 6, 9, 4b)과 구성요소 제거 비교. 사용법: python3 mm_extrap.py extrap|loso. 결과: mm_extrap_results.json / mm_loso_results.json"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, mm_law as L
mode = sys.argv[1]
df = L.load(); fitdf = df[df.split == "fit"]
allrows = L.points(fitdf)
scale_of = {m: i for i, m in enumerate(L.SCALE_ORDER)}
def sub(pred):
    return [x for x in allrows if pred(scale_of[x["model"]])]
VAR = {"full": (), "no_transfer": ("transfer",), "no_capacity": ("capacity",), "no_repetition": ("repetition",),
       "chinchilla_only": ("transfer", "capacity", "repetition")}
def do(train, test, drops, n_start=8, seed=21):
    Ptr, Pte = L.pack(train), L.pack(test)
    u = L.uni_init(train, n_grid=15)
    t, c, _ = L.fit(Ptr, drop=drops, n_start=n_start, seed=seed, th0=u)
    mt = L.metrics(t, Ptr, drops); me = L.metrics(t, Pte, drops)
    # 모달리티별 최대 상대오차
    e = np.exp(L.predict_log(t, Pte, drops) - Pte["y"]) - 1
    per = {L.MODS[k]: float(np.max(np.abs(e[Pte["m"] == k]))) for k in range(3)}
    return {"train": mt, "test": me, "test_max_by_mod": per, "theta": dict(zip(L.NAMES, t.tolist()))}
out = {}
if mode == "extrap":
    for R, last in enumerate([1, 2, 3, 4], start=1):
        tr = sub(lambda s: s <= last); te = sub(lambda s: s == 5)
        out[f"R{R}"] = {"n_train_points": len(tr), "n_train_runs": len({x['run'] for x in tr})}
        for nm, d in VAR.items():
            r = do(tr, te, d); out[f"R{R}"][nm] = r
            print(f"R{R} {nm:16s} train rmse {r['train']['rmse_log']:.4f} | M6 rmse {r['test']['rmse_log']:.4f} max {100*r['test']['max_rel']:.2f}% by {({k: round(100*v,2) for k,v in r['test_max_by_mod'].items()})}", flush=True)
else:
    for hold in [1, 2, 3, 4]:
        tr = sub(lambda s: s != hold); te = sub(lambda s: s == hold)
        out[f"hold_M{hold+1}"] = {}
        for nm in ["full", "no_transfer", "chinchilla_only"]:
            r = do(tr, te, VAR[nm]); out[f"hold_M{hold+1}"][nm] = r
            print(f"hold M{hold+1} {nm:16s} rmse {r['test']['rmse_log']:.4f} max {100*r['test']['max_rel']:.2f}%", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), f"mm_{mode}_results.json"), "w"), indent=1)
