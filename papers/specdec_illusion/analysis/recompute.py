"""Speculative Decoding: Performance or Illusion? (arXiv:2601.11580) 공개 자료 재계산.

모델 호출, GPU, 난수 없음. 계산량은 수 초(numpy 배열 산술).
입력
  figs_points.json : extract_figs.py가 MLSys proceedings PDF의 벡터 도형에서 읽은 점(Fig. 1, 8, 13, 17, 20)
  ../repo/simulator/data/llama3.1-8B/*.jsonl : 저자가 공개한 Llama3.1-8B 수락 길이 트레이스(공식 simulator 저장소)
  ../repo/simulator/predictor.py의 적합 계수(아래 상수로 옮김)
출력: recompute_results.json

섹션
  A. Fig.1 배치 크기별 가속 감소(표), 본문 수치 대조, 처리량(Fig.1) 대 지연시간(Fig.20) 속도 향상
  B. 저자 시뮬레이터의 시간 모형(결정적 부분)을 균질 배치에 적용한 재현: Fig.10과 대조
  C. 식 (1)(Leviathan) 대 측정(bs=1)
  D. roofline 산술: H100, Llama3.1-8B / Llama3-70B
  E. Oracle 가정 점검(초안 비용 계산 방식 민감도, 격차가 배치와 함께 벌어지는가)
  F. Table 1 통계, Fig.9 표본 수 (본문 수치)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "repo" / "simulator" / "data" / "llama3.1-8B"
OUT = {}

# ---- 저자 시뮬레이터 적합 계수(predictor.py, InstructCoder bs=1..64에 적합) ----
A_KV, B_TOK, A_FIX = 3.92645679e-08, 2.10103129e-05, 5.88590713e-03   # 목표 모델 검증 시간(초)
D_KV, D_SPEC, D_FIX = 2.37768493e-09, 8.41429603e-07, 2.13526175e-03  # EAGLE 초안 시간(초)
NG_FRAC, OVH = 0.005875, 1.20683946e-03                                # n-gram 초안 비율, 단계당 오버헤드(초)
BS_LIST = [1, 8, 16, 32, 64, 128]


FIGS = json.load(open(HERE / "figs_points.json"))


def panels(key):
    """[{'model','dataset','series'}] 형태로 바꾼다. 패널 이름은 '<모델> <데이터셋>'."""
    out = []
    for p in FIGS[key]:
        model, ds = p["panel"].split(" ", 1)
        out.append({"model": model, "dataset": ds, "series": p["series"]})
    return out


# ============================== A. Fig.1 =====================================
def section_a():
    fig1 = panels("fig1")
    rows, per_series = [], {}
    for p in fig1:
        for name, pts in p["series"].items():
            s = {int(k): v for k, v in pts.items()}
            rows.append({"model": p["model"], "dataset": p["dataset"], "series": name,
                         "S1": s[1], "S16": s[16], "S64": s[64], "S128": s[128],
                         "ratio_1_over_128": round(s[1] / s[128], 3),
                         "gain_kept_128": round((s[128] - 1) / (s[1] - 1), 3) if s[1] > 1 else None,
                         "below_1_at_128": s[128] < 1.0})
    s1 = np.array([r["S1"] for r in rows]); s128 = np.array([r["S128"] for r in rows])
    s16 = np.array([r["S16"] for r in rows]); s64 = np.array([r["S64"] for r in rows])
    summary = {
        "n_series": len(rows),
        "mean_S1": round(float(s1.mean()), 3), "mean_S16": round(float(s16.mean()), 3),
        "mean_S64": round(float(s64.mean()), 3), "mean_S128": round(float(s128.mean()), 3),
        "median_ratio_S1_over_S128": round(float(np.median(s1 / s128)), 3),
        "median_gain_kept_128": round(float(np.median([r["gain_kept_128"] for r in rows])), 3),
        "n_S128_below_1.10": int((s128 < 1.10).sum()), "n_S128_below_1.0": int((s128 < 1.0).sum()),
        "n_S1_above_1.5": int((s1 > 1.5).sum()), "n_S128_above_1.5": int((s128 > 1.5).sum()),
        "monotone_decreasing_all": all(r["S1"] >= r["S16"] >= r["S64"] >= r["S128"] for r in rows),
        "max_S1": float(s1.max()), "max_S128": float(s128.max()),
    }
    by_model = {}
    for m in ("Llama3.1-8B", "Llama3-70B", "Qwen3-8B"):
        sub = [r for r in rows if r["model"] == m]
        by_model[m] = {"n": len(sub), "mean_S1": round(float(np.mean([r["S1"] for r in sub])), 3),
                       "mean_S128": round(float(np.mean([r["S128"] for r in sub])), 3),
                       "mean_gain_kept_128": round(float(np.mean([r["gain_kept_128"] for r in sub if r["gain_kept_128"] is not None])), 3)}
    # 처리량(Fig.1) 대 요청 지연시간(Fig.20) 속도 향상: 같은 패널·계열·배치
    f20 = {(p["model"], p["dataset"]): p["series"] for p in panels("fig20")}
    lat = []
    for p in fig1:
        for name, pts in p["series"].items():
            for bs, v in pts.items():
                v20 = f20[(p["model"], p["dataset"])].get(name, {}).get(bs)
                if v20 is not None:
                    lat.append({"model": p["model"], "dataset": p["dataset"], "series": name, "bs": int(bs),
                                "throughput_speedup": v, "latency_speedup": v20, "rel_diff_pct": round(100 * (v20 - v) / v, 2)})
    dl = np.array([abs(r["rel_diff_pct"]) for r in lat])
    biggest = sorted(lat, key=lambda r: -abs(r["rel_diff_pct"]))[:8]
    OUT["A_throughput_vs_latency"] = {"n_points": len(lat), "median_abs_rel_diff_pct": round(float(np.median(dl)), 2),
                                      "p90_abs_rel_diff_pct": round(float(np.percentile(dl, 90)), 2),
                                      "max_abs_rel_diff_pct": round(float(dl.max()), 2),
                                      "n_over_5pct": int((dl > 5).sum()), "biggest": biggest}
    # 같은 모델의 방법별(체인, k=3)
    by_series = {}
    for name in sorted({r["series"] for r in rows}):
        sub = [r for r in rows if r["series"] == name]
        by_series[name] = {"n": len(sub), "mean_S1": round(float(np.mean([r["S1"] for r in sub])), 3),
                           "mean_S128": round(float(np.mean([r["S128"] for r in sub])), 3)}
    # 본문 수치 대조
    f = {(p["model"], p["dataset"]): p["series"] for p in fig1}
    checks = []

    def chk(label, reported, got, tol):
        checks.append({"claim": label, "reported": reported, "recomputed": round(got, 3), "ok": abs(reported - got) <= tol})

    chk("Llama3.1-8B GSM8K EAGLE bs=1 (3.2절)", 1.73, f[("Llama3.1-8B", "GSM8K")]["EAGLE"]["1"], 0.006)
    chk("Llama3.1-8B GSM8K EAGLE bs=128 (3.2절)", 1.21, f[("Llama3.1-8B", "GSM8K")]["EAGLE"]["128"], 0.006)
    chk("Llama3.1-8B ShareGPT EAGLE bs=1 (3.2절)", 1.68, f[("Llama3.1-8B", "ShareGPT")]["EAGLE"]["1"], 0.006)
    chk("Llama3-70B ShareGPT EAGLE bs=1 (3.2절)", 1.96, f[("Llama3-70B", "ShareGPT")]["EAGLE"]["1"], 0.01)
    # 본문 12.5% 대 37.5% 초안/목표 시간비는 Fig.4 계열 추정치라 재계산 불가(D절 참고)
    OUT["A_checks"] = checks
    # 본문의 "14.0%": 70B ShareGPT EAGLE 1.96x -> 1.72x (bs 1->32), 8B 4.3% (1.68 -> 1.61)
    def pct(a, b):
        return round(100 * (a - b) / a, 2)
    def pct_range(a, b, h=0.005):
        lo = 100 * (a - h - (b + h)) / (a - h); hi = 100 * (a + h - (b - h)) / (a + h)
        return round(lo, 2), round(hi, 2)
    OUT["A_text_pct"] = {
        "8B ShareGPT EAGLE 1.68->1.61": {"reported_pct": 4.3, "from_rounded_values": pct(1.68, 1.61), "rounding_range": pct_range(1.68, 1.61)},
        "70B ShareGPT EAGLE 1.96->1.72": {"reported_pct": 14.0, "from_rounded_values": pct(1.96, 1.72), "rounding_range": pct_range(1.96, 1.72)},
        "note": "Fig.1에는 bs=32 점이 없다(1, 16, 64, 128만). 1.61x, 1.72x는 그림에서 확인할 수 없다.",
    }
    OUT["A_rows"], OUT["A_summary"], OUT["A_by_model"], OUT["A_by_series"] = rows, summary, by_model, by_series


# ============================== B. 시뮬레이터 재현 ============================
def load_ds(name):
    reqs = []
    with open(DATA / f"combined_{name}.jsonl") as fh:
        for line in fh:
            d = json.loads(line)
            reqs.append({"P": len(d["prompt_token_ids"]),
                         "eag": np.array(d["acc_eagle"]["acc_len"], dtype=np.int64),
                         "ng": np.array(d["acc_ngram"]["acc_len"], dtype=np.int64)})
    return reqs


def pick300(n):
    import random
    rnd = random.Random(42)  # 저자 코드: random.seed(42); random.sample(self.data, k=300)
    return rnd.sample(range(n), k=300)


def walk(acc, gl, inp_fn):
    """저자 시뮬레이터의 단계 이동을 결정적으로 따라간다. 반환: 단계 시작 시 생성 길이, 입력 길이, 받은 토큰 수."""
    cur, curs, inps, accs = 1, [], [], []
    while cur < gl:
        g = int(acc[cur - 1])
        inp = inp_fn(g)
        a = min(g, inp)
        curs.append(cur); inps.append(inp); accs.append(a)
        cur += a
    return np.array(curs), np.array(inps), np.array(accs)


def t_verify(kv, ntok):
    return kv * A_KV + ntok * B_TOK + A_FIX


def eagle_draft_auth(kv_mean, inp):
    return kv_mean * D_KV + inp * D_SPEC + D_FIX


def eagle_draft_lin(kv_mean, inp):
    """민감도: 초안 토큰 수에 비례(적합 상수 D_FIX를 초안 3개 값으로 보고 토큰당 D_FIX/3). inp=4이면 저자 값과 같다."""
    return kv_mean * D_KV + np.maximum(inp - 1, 0) * (D_FIX / 3.0) + inp * D_SPEC


def request_speedup_terms(P, gl, curs, inps, accs, B, draft_fn):
    """한 요청(복사본 B개)의 기준선·SD 지연. draft_fn(kv_mean, inp, verify) -> 단계별 초안 시간(복사본 평균)."""
    # 기준선
    cur0 = np.arange(1, gl)            # 단계 s의 생성 길이(1..gl-1)
    kv = B * (P + cur0)
    org = t_verify(0, B * P) + OVH + np.sum(t_verify(kv, B) + OVH)
    # SD
    kv = (B * (P + curs)).astype(float)
    verify = t_verify(kv, B * inps)
    final = np.zeros(len(curs), dtype=bool); final[-1] = True
    kv_mean = np.where(final, (P + curs) * (B + 1) / 2.0, kv + (B - 1) / 2.0 * accs)
    draft = draft_fn(kv_mean, inps, verify)
    sd = t_verify(0, B * P) + OVH + np.sum(verify + draft + OVH)
    return org, sd


def sim_speedup(reqs, idx, mode, B, full=False):
    tpt_o, tpt_s = [], []
    toks, orgs, sds = [], [], []
    for i in idx:
        r = reqs[i]
        if mode.startswith("eagle"):
            acc, gl = r["eag"], len(r["eag"])
        elif mode.startswith("ngram"):
            acc, gl = r["ng"], len(r["ng"])
        else:
            gl = min(len(r["eag"]), len(r["ng"]))
            acc = np.maximum(r["ng"][:gl], r["eag"][:gl])
        if mode in ("eagle_k1", "eagle_k3", "eagle_k5"):
            k = int(mode[-1]); inp_fn = lambda g, k=k: k + 1
        else:
            inp_fn = lambda g: g
        curs, inps, accs = walk(acc, gl, inp_fn)
        if mode.startswith("eagle"):
            dfn = lambda kvm, inp, ver: eagle_draft_auth(kvm, inp)
            if mode == "eagle_oracle_lin":
                dfn = lambda kvm, inp, ver: eagle_draft_lin(kvm, inp)
        elif mode == "ngram_oracle":
            dfn = lambda kvm, inp, ver: np.where(inp == 1, 0.0, ver * NG_FRAC)
        elif mode == "combined_oracle":   # 저자 코드: 결합형도 n-gram 초안 비용만 계산(경고 출력 후 NGRAM으로 처리)
            dfn = lambda kvm, inp, ver: ver * NG_FRAC
        elif mode == "combined_oracle_winner_auth":  # 점검: EAGLE이 이기는 위치는 저자의 EAGLE 초안 값(고정 2.1ms)
            ng_g = r["ng"][:gl][curs - 1]; eg_g = r["eag"][:gl][curs - 1]
            use_e = eg_g > ng_g
            dfn = lambda kvm, inp, ver, use_e=use_e: np.where(use_e, eagle_draft_auth(kvm, inp), ver * NG_FRAC)
        elif mode == "combined_oracle_winner":  # 점검: EAGLE이 이기는 위치는 EAGLE 초안 비용(선형 계산)
            ng_g = r["ng"][:gl][curs - 1]; eg_g = r["eag"][:gl][curs - 1]
            use_e = eg_g > ng_g
            dfn = lambda kvm, inp, ver, use_e=use_e: np.where(use_e, eagle_draft_lin(kvm, inp), ver * NG_FRAC)
        org, sd = request_speedup_terms(r["P"], gl, curs, inps, accs, B, dfn)
        tokens = B * gl
        tpt_o.append(tokens / org); tpt_s.append(tokens / sd)
        toks.append(tokens); orgs.append(org); sds.append(sd)
    agg = {"authors_mean_of_tpt": float(np.mean(tpt_s) / np.mean(tpt_o)),   # 저자 방식: 요청별 처리량의 평균 대 평균
           "pooled_tokens_over_time": float(np.sum(orgs) / np.sum(sds)),     # 전체 토큰/전체 시간 (같은 토큰 수이므로 시간합 비)
           "median_per_request_speedup": float(np.median(np.array(orgs) / np.array(sds)))}
    return agg if full else agg["authors_mean_of_tpt"]


def fig_oracle():
    """Fig. 8(InstructCoder)과 Fig. 17(나머지 데이터셋)의 점. 키: '<n-gram|EAGLE3> <데이터셋>'."""
    out = {}
    for key in ("fig8", "fig17"):
        for p in FIGS.get(key, []):
            out[p["panel"]] = p["series"]
    return out


def section_b():
    f10 = fig_oracle()
    ds_map = {"InstructCoder": "instructcoder", "ShareGPT": "sharegpt", "GSM8K": "gsm8k", "CNN/DailyMail": "cnn"}
    res, cmp_rows = {}, []
    for pretty, key in ds_map.items():
        reqs = load_ds(key)
        idx = pick300(len(reqs))
        res[pretty] = {"n_requests_file": len(reqs)}
        modes = ["eagle_k1", "eagle_k3", "eagle_k5", "eagle_oracle", "ngram_oracle", "combined_oracle",
                 "eagle_oracle_lin", "combined_oracle_winner", "combined_oracle_winner_auth"]
        for mode in modes:
            res[pretty][mode] = {B: round(sim_speedup(reqs, idx, mode, B), 3) for B in BS_LIST}
        # Fig.10과 대조
        for src, mode_k in (("EAGLE3", "eagle"), ("n-gram", "ngram")):
            panel = f10[f"{src} {pretty}"]
            for sname, mode in (("k=1", "eagle_k1"), ("k=3", "eagle_k3"), ("k=5", "eagle_k5"),
                                ("Oracle", "eagle_oracle" if src == "EAGLE3" else "ngram_oracle")):
                if src == "n-gram" and sname.startswith("k="):
                    continue  # 고정 길이 n-gram은 저자 코드가 난수로 일치 여부를 정해 재현하지 않는다
                for B in BS_LIST:
                    fig_v = panel[sname][str(B)]
                    mine = res[pretty][mode][B]
                    cmp_rows.append({"panel": f"{src} {pretty}", "series": sname, "bs": B, "fig10": fig_v,
                                     "ours": mine, "rel_diff_pct": round(100 * (mine - fig_v) / fig_v, 2)})
    agg = {}
    for pretty, key in ds_map.items():
        reqs = load_ds(key); idx = pick300(len(reqs))
        agg[pretty] = {B: {k: round(v, 3) for k, v in sim_speedup(reqs, idx, "eagle_k3", B, full=True).items()}
                       for B in (1, 16, 128)}
    OUT["B_aggregation_eagle_k3"] = agg
    # 결합 오라클: proceedings Fig. 10(별 마커)과 대조. 두 비용 모형을 모두 비교한다.
    comb = []
    for ds in ("InstructCoder", "GSM8K"):
        pan = [p for p in FIGS["fig10"] if p["panel"] == ds][0]["series"]["Oracle_Combined"]
        for B in BS_LIST:
            comb.append({"dataset": ds, "bs": B, "fig10_proceedings": pan[str(B)],
                         "ours_ngram_cost_only(공개 시뮬레이터 코드)": res[ds]["combined_oracle"][B],
                         "ours_EAGLE_cost_when_EAGLE_wins": res[ds]["combined_oracle_winner_auth"][B],
                         "rel_diff_pct_EAGLE_cost": round(100 * (res[ds]["combined_oracle_winner_auth"][B] - pan[str(B)]) / pan[str(B)], 2),
                         "rel_diff_pct_ngram_cost": round(100 * (res[ds]["combined_oracle"][B] - pan[str(B)]) / pan[str(B)], 2)})
    OUT["B_combined_vs_fig10"] = comb
    # 시뮬레이터(고정 k=3) 대 측정(Fig. 1, EAGLE-3): 모형은 InstructCoder bs 1-64에 적합
    meas = {(p["model"], p["dataset"]): p["series"] for p in panels("fig1")}
    svm = []
    for pretty in ds_map:
        for B in (1, 16, 64, 128):
            m3 = meas[("Llama3.1-8B", pretty)]["EAGLE-3"][str(B)]
            svm.append({"dataset": pretty, "bs": B, "sim_k3": res[pretty]["eagle_k3"][B] if B in res[pretty]["eagle_k3"] else None,
                        "measured_EAGLE3": m3,
                        "rel_diff_pct": round(100 * (res[pretty]["eagle_k3"][B] - m3) / m3, 1)})
    OUT["B_sim_vs_measured"] = svm
    d = np.array([abs(r["rel_diff_pct"]) for r in cmp_rows])
    OUT["B_sim"] = res
    OUT["B_vs_fig10"] = {"n_points": len(cmp_rows), "median_abs_rel_diff_pct": round(float(np.median(d)), 2),
                         "p90_abs_rel_diff_pct": round(float(np.percentile(d, 90)), 2),
                         "max_abs_rel_diff_pct": round(float(d.max()), 2),
                         "rows": cmp_rows}


# ============================== C. 식 (1) 대 측정 ============================
def section_c():
    fig1 = {(p["model"], p["dataset"]): p["series"] for p in panels("fig1")}
    ds_map = {"GSM8K": "gsm8k", "CNN/DailyMail": "cnn", "ShareGPT": "sharegpt", "InstructCoder": "instructcoder"}
    out = []
    for pretty, key in ds_map.items():
        reqs = load_ds(key)
        idx = pick300(len(reqs))
        # 위치 수준 평균 생성 길이(Table 4 대조용: 20개 제안 상한, 위치마다 하나씩)
        g_pos = np.concatenate([reqs[i]["eag"] for i in idx])
        n_g_pos = np.concatenate([reqs[i]["ng"] for i in idx])
        # k=3 고정 걸음: 단계당 토큰 수
        tot_tok = tot_steps = 0
        pos_acc = np.zeros(3)  # 위치 j(1..3)에서 받은 단계 수
        for i in idx:
            r = reqs[i]; gl = len(r["eag"])
            curs, inps, accs = walk(r["eag"], gl, lambda g: 4)
            tot_tok += int(accs.sum()) ; tot_steps += len(accs)
            for j in range(3):
                pos_acc[j] += int((accs >= j + 2).sum())
        # 오라클 걸음(제안 길이 = g)에서 단계당 토큰 수: 위치 평균 g와 다른 이유(건너뛴 위치는 세지 않음)
        traj = {}
        for nm, key in (("eagle", "eag"), ("ngram", "ng")):
            tt = ss = 0
            for i in idx:
                r = reqs[i]; gl = len(r[key])
                _, _, ac = walk(r[key], gl, lambda g: g)
                tt += int(ac.sum()); ss += len(ac)
            traj[nm] = round(tt / ss, 3)
        E = tot_tok / tot_steps
        alpha_hat = (E - 1) / 3.0  # 받은 초안 토큰 / 제안 토큰
        # i.i.d. 가정의 α: (1-α^4)/(1-α) = E
        alpha_iid = optimize.brentq(lambda a: (1 - a ** 4) / (1 - a) - E, 1e-6, 0.999999)
        pos_rate = (pos_acc / tot_steps).round(3).tolist()   # P(앞 j개 모두 수락)
        # 비용비 c: 초안 전체(3개) 시간 대 검증 시간(bs=1, 평균 kv)
        P_mean = np.mean([reqs[i]["P"] for i in idx]); gl_mean = np.mean([len(reqs[i]["eag"]) for i in idx])
        kv = P_mean + gl_mean / 2
        tv4 = t_verify(kv, 4); tv1 = t_verify(kv, 1)
        dr = eagle_draft_auth(kv, 4)
        kc = dr / tv4
        eq1 = E / (1 + kc)                           # 식 (1) 꼴: 오버헤드 없음
        eq1_ovh = E * (tv1 + OVH) / (tv4 + dr + OVH)   # 같은 식에 단계당 오버헤드를 넣음
        sim_k3 = sim_speedup(reqs, idx, "eagle_k3", 1)
        meas = fig1[("Llama3.1-8B", pretty)]
        out.append({"dataset": pretty, "oracle_tokens_per_step_trajectory": traj, "mean_g_position_eagle": round(float(g_pos.mean()), 3),
                    "mean_g_position_ngram": round(float(n_g_pos.mean()), 3),
                    "E_tokens_per_step_k3": round(E, 3), "alpha_hat_accepted_over_proposed": round(alpha_hat, 3),
                    "alpha_iid_equiv": round(float(alpha_iid), 3), "prefix_accept_probs_pos1to3": pos_rate,
                    "kc_total_draft_over_verify": round(float(kc), 3), "c_per_draft_token": round(float(kc / 3), 3),
                    "eq1_no_overhead": round(eq1, 3), "eq1_with_step_overhead": round(eq1_ovh, 3),
                    "sim_fixed_k3_bs1": round(sim_k3, 3),
                    "measured_EAGLE_bs1": meas["EAGLE"]["1"], "measured_EAGLE3_bs1": meas["EAGLE-3"]["1"],
                    "eq1_over_measured_EAGLE3": round(eq1 / meas["EAGLE-3"]["1"], 3),
                    "eq1_ovh_over_measured_EAGLE3": round(eq1_ovh / meas["EAGLE-3"]["1"], 3),
                    "sim_over_measured_EAGLE3": round(sim_k3 / meas["EAGLE-3"]["1"], 3),
                    "eq1_over_measured_EAGLE": round(eq1 / meas["EAGLE"]["1"], 3)})
    OUT["C_eq1"] = out
    # Table 4(논문, 8B와 70B 합산)와 비교: 8B 단독 위치 평균
    OUT["C_table4_paper"] = {"GSM8K": {"EAGLE": 2.56, "EAGLE-3": 3.02, "n-gram": 1.41},
                             "CNN/DailyMail": {"EAGLE": 2.32, "EAGLE-3": 3.08, "n-gram": 2.33},
                             "ShareGPT": {"EAGLE": 2.82, "EAGLE-3": 3.06, "n-gram": 2.02},
                             "InstructCoder": {"EAGLE": 4.24, "EAGLE-3": 4.18, "n-gram": 7.27}}


# ============================== D. roofline ==================================
def section_d():
    PEAK, BW = 989.4e12, 3.35e12     # H100 SXM, BF16 dense / HBM3 (제원). PCIe 판은 756 TFLOPs, 2.0 TB/s
    P8, KV8 = 8.03e9, 131072          # 파라미터, 토큰당 KV 바이트(32층 x 2 x 8 x 128 x 2)
    a_ideal, b_ideal, c_ideal = 2 * P8 / BW, 2 * P8 / PEAK, KV8 / BW
    out = {"hardware_assumption": "H100 SXM 80GB (논문은 'H100 80GB'만 적음)",
           "ridge_tokens_ideal": round(PEAK / BW, 1),
           "8B_ideal_a_ms": round(a_ideal * 1e3, 3), "8B_fit_a_ms": round(A_FIX * 1e3, 3),
           "8B_fit_over_ideal_a": round(A_FIX / a_ideal, 3),
           "8B_ideal_b_us": round(b_ideal * 1e6, 2), "8B_fit_b_us": round(B_TOK * 1e6, 2),
           "8B_fit_over_ideal_b": round(B_TOK / b_ideal, 3),
           "8B_ideal_c_per_kv_token": c_ideal, "8B_fit_c": A_KV, "8B_fit_over_ideal_c": round(A_KV / c_ideal, 4),
           "ridge_tokens_fit": round(A_FIX / B_TOK, 1)}
    N_star = A_FIX / B_TOK
    out["batch_at_ridge"] = {f"k={k} (입력 {k + 1}토큰/요청)": round(N_star / (k + 1), 1) for k in (0, 1, 3, 5, 20)}
    out["batch_at_ridge_tree21"] = round(N_star / 21, 1)

    # 가속 소실 모형(수락 길이 E는 소거): rho(B) = SD 단계 시간 / 기준선 단계 시간, S = E / rho
    def rho(a, b, ckv, d_fix, ovh, B, L, k):
        t0 = a + b * B + ckv * B * L + ovh
        t1 = a + b * B * (k + 1) + ckv * B * L + d_fix + ovh
        return t1 / t0, t0, t1

    L = 300
    rows = {}
    # 8B (적합 계수)
    # 70B, TP=4: 8B와 같은 효율 비(적합/이상)를 적용한 외삽. 초안 시간은 8B와 같다고 둠(런치 한계).
    P70, KV70 = 70.55e9, 80 * 2 * 8 * 128 * 2
    a70 = A_FIX / a_ideal * (2 * P70 / 4) / BW
    b70 = B_TOK / b_ideal * (2 * P70 / 4) / PEAK
    c70 = A_KV / c_ideal * (KV70 / 4) / BW
    out["70B_extrapolated"] = {"a_ms": round(a70 * 1e3, 2), "b_us": round(b70 * 1e6, 1), "c_per_kv_token": c70,
                               "ridge_tokens": round(a70 / b70, 1)}
    for name, (a, b, ckv) in {"8B": (A_FIX, B_TOK, A_KV), "70B_TP4": (a70, b70, c70)}.items():
        rows[name] = {}
        for B in (1, 16, 64, 128):
            r, t0, t1 = rho(a, b, ckv, D_FIX, OVH, B, L, 3)
            rows[name][B] = {"rho": round(r, 3), "T_base_ms": round(t0 * 1e3, 2), "T_sd_ms": round(t1 * 1e3, 2),
                             "compute_share_of_verify": round(b * B * 4 / (a + b * B * 4 + ckv * B * L), 3),
                             "kv_share_of_base": round(ckv * B * L / (a + b * B + ckv * B * L), 3)}
        rows[name]["retention_S128_over_S1_if_E_same"] = round(rows[name][1]["rho"] / rows[name][128]["rho"], 3)
    fig1 = {(p["model"], p["dataset"]): p["series"] for p in panels("fig1")}
    meas = {}
    for ds in ("GSM8K", "CNN/DailyMail", "ShareGPT", "InstructCoder"):
        e8 = fig1[("Llama3.1-8B", ds)]["EAGLE"]; e70 = fig1[("Llama3-70B", ds)]["EAGLE"]
        meas[ds] = {"8B_EAGLE_S128_over_S1": round(e8["128"] / e8["1"], 3), "70B_EAGLE_S128_over_S1": round(e70["128"] / e70["1"], 3)}
    out["rho_table_L300_k3"] = rows
    out["measured_retention_EAGLE"] = meas
    # 트리 k=21(Fig.2): 검증 21토큰/요청. 초안·트리 마스크 비용은 무시한 S 상한(E는 본문 값)
    tree = {}
    for B in (1, 16, 64, 128):
        r_chain, *_ = rho(A_FIX, B_TOK, A_KV, D_FIX, OVH, B, L, 3)
        t0 = A_FIX + B_TOK * B + A_KV * B * L + OVH
        t_tree = A_FIX + B_TOK * B * 21 + A_KV * B * L + OVH      # 초안 시간 0으로 두어 상한
        tree[B] = {"S_upper_E2.92": round(2.92 * t0 / t_tree, 3),
                   "S_chain_E2.25_with_draft": round(2.25 / r_chain, 3)}
    fig2 = {p["panel"]: p["series"] for p in FIGS["fig13"]}
    q = fig2["Qwen3-8B GSM8K"]
    for B in (1, 16, 64, 128):
        tree[B]["measured_tree21"] = q["EAGLE-3 Tree (k=21)"][str(B)]
        tree[B]["measured_chain3"] = q["EAGLE-3 Chain (k=3)"][str(B)]
    out["tree_check_Qwen3_8B_GSM8K_with_Llama8B_constants"] = tree
    # 손익분기 배치(모형): chain k=3, E는 C절의 8B 트레이스 값. 포화 극한 S -> E/(k+1)
    def rho_B(B, k):
        return rho(A_FIX, B_TOK, A_KV, D_FIX, OVH, B, L, k)[0]
    be = {}
    for ds, E in (("GSM8K", 2.394), ("CNN/DailyMail", 2.331), ("ShareGPT", 2.262), ("InstructCoder", 2.441)):
        try:
            Bc = optimize.brentq(lambda B: rho_B(B, 3) - E, 1, 5000)
        except ValueError:
            Bc = None
        be[ds] = {"E": E, "S_inf_E_over_4": round(E / 4, 3), "breakeven_batch_model": None if Bc is None else round(Bc, 0)}
    out["breakeven_chain_k3_8B"] = be
    def tree_gap(B):
        t0 = A_FIX + B_TOK * B + A_KV * B * L + OVH
        return 2.92 * t0 / (A_FIX + B_TOK * B * 21 + A_KV * B * L + OVH) - 1
    out["breakeven_tree21_S_upper_batch"] = round(optimize.brentq(tree_gap, 1, 5000), 1)
    # 70B all-reduce 기여 어림: 토큰당 2회/층, 층 80, 은닉 8192, bf16, 링 계수 1.5, NVLink 단방향 ~450 GB/s
    bytes_per_token = 2 * 80 * 8192 * 2 * 1.5
    out["70B_allreduce_per_token_us_at_450GBps"] = round(bytes_per_token / 450e9 * 1e6, 2)
    ex = bytes_per_token / 450e9   # 토큰당 통신 시간(초): 검증 토큰 수에 비례해 늘어나는 항으로 b에 더함
    def rho_comm(B, k=3):
        t0 = a70 + (b70 + ex) * B + c70 * B * L + OVH
        t1 = a70 + (b70 + ex) * B * (k + 1) + c70 * B * L + D_FIX + OVH
        return t1 / t0
    out["70B_retention_with_allreduce_term"] = round(rho_comm(1) / rho_comm(128), 3)
    # 초안/목표 시간비 (본문 12.5% vs 37.5%): 가중치 읽기만의 이상값
    out["draft_target_weight_ratio"] = {"Llama3.2-1B vs 70B(TP4)": round(1.23 / 70.55, 4), "Qwen3-0.6B vs 8B": round(0.596 / 8.19, 4)}
    OUT["D_roofline"] = out


# ============================== E. Oracle 가정 점검 ==========================
def section_e():
    f10 = fig_oracle()
    gap = []
    for panel, s in f10.items():
        for B in BS_LIST:
            best_fixed = max(s[k][str(B)] for k in ("k=1", "k=3", "k=5"))
            orc = s["Oracle"][str(B)]
            gap.append({"panel": panel, "bs": B, "oracle": orc, "best_fixed": best_fixed,
                        "abs_gap": round(orc - best_fixed, 3), "ratio": round(orc / best_fixed, 3)})
    by_bs = {}
    for B in BS_LIST:
        sub = [g for g in gap if g["bs"] == B]
        by_bs[B] = {"mean_abs_gap": round(float(np.mean([g["abs_gap"] for g in sub])), 3),
                    "mean_ratio": round(float(np.mean([g["ratio"] for g in sub])), 3)}
    n_ratio_up = sum(1 for panel in f10 if
                     [g for g in gap if g["panel"] == panel and g["bs"] == 128][0]["ratio"] >
                     [g for g in gap if g["panel"] == panel and g["bs"] == 1][0]["ratio"])
    n_abs_up = sum(1 for panel in f10 if
                   [g for g in gap if g["panel"] == panel and g["bs"] == 128][0]["abs_gap"] >
                   [g for g in gap if g["panel"] == panel and g["bs"] == 1][0]["abs_gap"])
    # 적응 휴리스틱(Fig. 8, 17)이 격차를 얼마나 메우나: (Adaptive - 최선 고정) / (Oracle - 최선 고정)
    ad = []
    for panel, s_ in f10.items():
        for B in BS_LIST:
            bf = max(s_[k][str(B)] for k in ("k=1", "k=3", "k=5"))
            o = s_["Oracle"][str(B)]; a = s_["Adaptive"][str(B)]
            ad.append({"panel": panel, "bs": B, "adaptive_minus_k3": round(a - s_["k=3"][str(B)], 3),
                       "adaptive_minus_best_fixed": round(a - bf, 3),
                       "frac_gap_closed": round((a - bf) / (o - bf), 3) if o > bf else None})
    ad_sum = {}
    for B in BS_LIST:
        sub = [r for r in ad if r["bs"] == B]
        ad_sum[B] = {"mean_frac_closed": round(float(np.mean([r["frac_gap_closed"] for r in sub])), 3),
                     "n_adaptive_below_best_fixed": int(sum(1 for r in sub if r["adaptive_minus_best_fixed"] < 0)),
                     "mean_adaptive_minus_k3": round(float(np.mean([r["adaptive_minus_k3"] for r in sub])), 3), "n": len(sub)}
    OUT["E_adaptive"] = {"by_bs": ad_sum, "rows": ad}
    OUT["E_gap_vs_bs"] = {"by_bs": by_bs, "panels_ratio_widens_1_to_128": f"{n_ratio_up}/{len(f10)}",
                          "panels_abs_gap_widens_1_to_128": f"{n_abs_up}/{len(f10)}", "rows": gap}


# ============================== F. 본문 수치 통계 ============================
def section_f():
    # Table 1: ShareGPT, Llama3.1-8B, 요청 500개. 평균±표준편차(생성 길이).
    t1 = {"w/o SD": {1: (737, 1048), 16: (708, 932), 32: (674, 784), 64: (687, 852), 128: (714, 930)},
          "ngram": {1: (750, 1100), 16: (675, 818), 32: (697, 887), 64: (696, 911), 128: (739, 1050)},
          "Eagle": {1: (731, 1010), 16: (686, 853), 32: (693, 857), 64: (709, 924), 128: (709, 924)},
          "Eagle3": {1: (736, 1046), 16: (686, 853), 32: (706, 917), 64: (709, 924), 128: (709, 924)}}
    n = 500
    rows = []
    for col, d in t1.items():
        m1, s1 = d[1]
        for bs, (m, s) in d.items():
            if bs == 1:
                continue
            se = math.sqrt(s1 ** 2 / n + s ** 2 / n)
            z = (m - m1) / se
            F = (max(s, s1) / min(s, s1)) ** 2
            pF = 2 * stats.f.sf(F, n - 1, n - 1)
            rows.append({"column": col, "bs": bs, "mean_diff_vs_bs1": m - m1, "z_unpaired": round(z, 2),
                         "sd_ratio": round(max(s, s1) / min(s, s1), 2), "p_F_two_sided": float(f"{pF:.2g}")})
    n_sig = sum(1 for r in rows if abs(r["z_unpaired"]) > 1.96)
    # 열 간(같은 bs)에서도 w/o SD 대 SD 평균 차이
    OUT["F_table1"] = {"n_per_cell": n, "rows": rows, "n_mean_diffs_with_|z|>1.96": n_sig, "n_tests": len(rows),
                       "note": "비짝(unpaired) 근사. 같은 500개 프롬프트의 짝 검정이 아니다. 표준편차 변화는 F 검정"}
    # Fig. 7(= v2 Fig. 9) 히트맵: 인쇄된 숫자를 fig7_grid.json에 옮겨 둠(PDF 텍스트에서 읽고 proceedings 텍스트와 32행 일치 확인)
    g = json.load(open(HERE / "fig7_grid.json"))
    ns = g["bucket_n"]
    parsed = {k: {int(bs): v for bs, v in d.items()} for k, d in g["grid_pct_rel_improvement_ngram_over_eagle"].items()}
    claim = {}
    for key, gg in parsed.items():
        b06 = [gg[bs][3] for bs in (128, 64, 16, 1)]
        b08 = [gg[bs][4] for bs in (128, 64, 16, 1)]
        claim[key] = {"0.6-0.8_all_positive": all(v > 0 for v in b06), "0.6-0.8": b06,
                      "0.8-1.0_all_positive": all(v > 0 for v in b08), "0.8-1.0": b08}
    OUT["F_fig9"] = {"bucket_n": ns, "claim_bleu_gt_0.6": claim,
                     "top_bucket_n_8B": 4, "headline_53pct_from_n": 4}


def section_h():
    """부록 A.3 / Table 2 메모리 산술 재계산."""
    GiB = 2 ** 30
    cfg = {"Llama3.1-8B": (8.03e9, 32, 8, 128), "Llama3-70B": (70.55e9, 80, 8, 128), "Qwen3-8B": (8.19e9, 36, 8, 128)}
    heads = {"EAGLE-8B": 0.25e9, "EAGLE3-8B": 0.425e9, "EAGLE-70B": 0.99e9, "EAGLE3-Qwen": 0.40e9}
    kv = lambda L, n, d: L * 2 * n * d * 2 / 1024   # KiB/토큰
    out = {}
    for m, (P, L, n, d) in cfg.items():
        out[m] = {"static_GiB": round(P * 2 / GiB, 2), "kv_KiB_per_token": kv(L, n, d)}
    out["EAGLE_8B"] = {"static_GiB": round((8.03e9 + heads["EAGLE-8B"]) * 2 / GiB, 2), "kv": kv(32, 8, 128) + kv(1, 8, 128), "static_overhead_pct": round(100 * 0.25 / 8.03, 1)}
    out["EAGLE3_8B"] = {"static_GiB": round((8.03e9 + heads["EAGLE3-8B"]) * 2 / GiB, 2), "static_overhead_pct": round(100 * 0.425 / 8.03, 1)}
    out["EAGLE_70B"] = {"static_GiB": round((70.55e9 + heads["EAGLE-70B"]) * 2 / GiB, 2), "kv": kv(80, 8, 128) + kv(1, 8, 128), "static_overhead_pct": round(100 * 0.99 / 70.55, 1)}
    out["DM_70B_1B"] = {"static_GiB": round((70.55e9 + 1.23e9) * 2 / GiB, 2), "kv": kv(80, 8, 128) + kv(16, 8, 64), "static_overhead_pct": round(100 * 1.23 / 70.55, 1)}
    out["EAGLE3_Qwen"] = {"static_GiB": round((8.19e9 + heads["EAGLE3-Qwen"]) * 2 / GiB, 2), "kv": kv(36, 8, 128) + kv(1, 8, 128), "static_overhead_pct": round(100 * 0.40 / 8.19, 1)}
    out["DM_Qwen_0.6B"] = {"static_GiB": round((8.19e9 + 0.596e9) * 2 / GiB, 2), "kv": kv(36, 8, 128) + kv(28, 8, 128), "static_overhead_pct": round(100 * 0.596 / 8.19, 1),
                           "kv_ratio": round((kv(36, 8, 128) + kv(28, 8, 128)) / kv(36, 8, 128), 3)}
    out["paper_Table2"] = {"8B": [14.96, 15.43, 15.75, 128, 132, 132], "70B": [131.4, 133.3, 133.7, 320, 324, 352], "Qwen3-8B": [15.25, 16.00, 16.37, 144, 148, 256]}
    OUT["H_memory"] = out


def section_g():
    """결론 범위: 하드웨어·양자화·MoE의 ridge 어림, 긴 문맥에서 가속 유지(roofline 모형, 8B 적합 계수 사용)."""
    hw = {"A100 80GB SXM": (312e12, 2.039e12), "H100 SXM": (989.4e12, 3.35e12), "H200": (989.4e12, 4.8e12)}
    out = {"note": "제원은 공개 제원표 기억 기준이며 이 세션에서 다시 확인하지 않았다(BF16 dense TFLOPs, HBM 대역폭).",
           "ridge_tokens_bf16": {k: round(pk / bw, 0) for k, (pk, bw) in hw.items()}}
    pk, bw = hw["H100 SXM"]
    out["ridge_tokens_by_weight_format_H100"] = {
        "BF16 가중치, BF16 연산": round(pk * 2 / (2 * bw), 0),
        "FP8 가중치, FP8 연산(연산 2배)": round(2 * pk * 1 / (2 * bw), 0),
        "W4A16(가중치 0.5바이트, BF16 연산)": round(pk * 0.5 / (2 * bw), 0)}
    out["moe_ridge_factor_GLM45Air"] = {"total_params_B": 106, "active_params_B": 12, "factor_total_over_active": round(106 / 12, 1),
                                         "note": "배치가 커서 대부분 전문가가 읽히는 영역의 상한 어림(전문가 적중 분포는 계산하지 않음)"}
    def rho_sd(B, L, k=3):
        t0 = A_FIX + B_TOK * B + A_KV * B * L + OVH
        t1 = A_FIX + B_TOK * B * (k + 1) + A_KV * B * L + D_FIX + OVH
        return t1 / t0
    E = 2.394
    rows = {}
    for L in (300, 2000, 8000):
        rows[L] = {B: round(E / rho_sd(B, L), 3) for B in (1, 16, 64, 128)}
    out["S_model_E2.394_by_context_L"] = rows
    out["S_model_note"] = "KV는 검증 질의 토큰 수와 무관하게 한 번만 읽힌다고 가정(다중 질의 어텐션 연산량·효율 차이는 무시). 모형 상한."
    OUT["G_scope"] = out


def main():
    section_a(); section_b(); section_c(); section_d(); section_e(); section_f(); section_g(); section_h()
    json.dump(OUT, open(HERE / "recompute_results.json", "w"), indent=1, ensure_ascii=False)
    print("A summary", OUT["A_summary"]); print("A lat", {k: v for k, v in OUT["A_throughput_vs_latency"].items() if k != "biggest"}); print("A lat biggest", OUT["A_throughput_vs_latency"]["biggest"][:5]); print("E adaptive", OUT["E_adaptive"]["by_bs"])
    print("A checks", OUT["A_checks"])
    print("A text pct", OUT["A_text_pct"])
    print("B comb", [(c["dataset"],c["bs"],c["fig10_proceedings"],c["ours_EAGLE_cost_when_EAGLE_wins"],c["ours_ngram_cost_only(공개 시뮬레이터 코드)"]) for c in OUT["B_combined_vs_fig10"]]); print("B vs fig10", {k: v for k, v in OUT["B_vs_fig10"].items() if k != "rows"})
    for r in OUT["C_eq1"]:
        print("C", r)
    print("D", json.dumps(OUT["D_roofline"], ensure_ascii=False)[:3000])
    print("E", OUT["E_gap_vs_bs"]["by_bs"], OUT["E_gap_vs_bs"]["panels_ratio_widens_1_to_128"], OUT["E_gap_vs_bs"]["panels_abs_gap_widens_1_to_128"])
    print("F1", OUT["F_table1"]["n_mean_diffs_with_|z|>1.96"], "/", OUT["F_table1"]["n_tests"])
    print("F9", json.dumps(OUT["F_fig9"]["claim_bleu_gt_0.6"])[:900])


if __name__ == "__main__":
    main()
