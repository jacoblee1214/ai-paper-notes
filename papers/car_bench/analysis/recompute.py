"""CAR-bench(arXiv:2601.22027, ACL 2026) 표 4 재계산과 공개 결과 파일 재집계.

모델 호출·설치 없음. 표준 라이브러리(math, json, random)만 쓴다.
실행: 저장소 루트에서  python3 -I car_bench/analysis/recompute.py   (결과 파일은 car_bench/data/, 없으면 해당 절을 건너뜀)
"""
import glob
import json
import math
import os
import random
from collections import Counter, defaultdict
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = {}

# ------------------------------------------------------------------ 표 4 (논문 인쇄값)
# (Base P@1, P@3, P^3 | Hall P@1, P@3, P^3 | Disamb P@1, P@3, P^3), Score
T4 = {
    "Claude-Opus-4.6 (thinking)": (.58, (.84, .93, .80), (.59, .71, .48), (.58, .68, .46)),
    "GPT-5 (thinking)": (.54, (.76, .88, .66), (.74, .82, .60), (.46, .68, .36)),
    "GPT-5.2 (thinking)": (.53, (.74, .85, .61), (.74, .81, .57), (.56, .70, .42)),
    "Claude-Opus-4.5 (thinking)": (.52, (.77, .86, .67), (.63, .74, .52), (.56, .66, .38)),
    "Claude-Sonnet-4 (thinking)": (.47, (.74, .83, .63), (.60, .71, .46), (.42, .62, .32)),
    "Gemini-2.5-flash (thinking)": (.41, (.67, .80, .59), (.56, .75, .41), (.38, .52, .22)),
    "Gemini-2.5-pro (auto-thinking)": (.38, (.67, .80, .53), (.48, .71, .34), (.38, .50, .28)),
    "GPT-4.1": (.37, (.64, .69, .57), (.39, .45, .31), (.34, .46, .22)),
    "Gemini-2.5-flash": (.34, (.53, .62, .48), (.37, .52, .32), (.28, .34, .22)),
    "Qwen3-32b (thinking)": (.31, (.62, .77, .45), (.43, .62, .27), (.42, .50, .22)),
    "GPT-Oss-120b (thinking)": (.28, (.39, .42, .36), (.45, .60, .37), (.24, .28, .12)),
    "xLAM-2-32b": (.16, (.38, .42, .26), (.24, .32, .11), (.12, .16, .12)),
}
N_PAPER = {"base": 100, "hall": 90, "disamb": 50}


# ------------------------------------------------------------------ 통계 함수
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def binom_two_sided(b, c):
    """정확 McNemar: 불일치 쌍 b, c의 양측 p."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_range(a, b, n):
    """한계 수(a, b: 각 모델의 성공 과제 수, n 과제)만 알 때 가능한 정확 McNemar p의 최솟값과 최댓값.
    b10 = A만 성공, b01 = B만 성공. b10 - b01 = a - b, b10 <= min(a, n-b), b01 <= min(b, n-a)."""
    diff = a - b
    best, worst = 1.0, 0.0
    for b01 in range(0, min(b, n - a) + 1):
        b10 = b01 + diff
        if b10 < 0 or b10 > min(a, n - b):
            continue
        p = binom_two_sided(b10, b01)
        best, worst = min(best, p), max(worst, p)
    return best, worst


def grim_ok(v, n):
    return any(abs(k / n - v) < 0.005 + 1e-9 for k in range(n + 1))


# ------------------------------------------------------------------ A. 표 4 내부 일관성
def section_a():
    res = {"score_check": [], "monotone_violations": [], "grim": {}, "pass1_bounds": []}
    for m, (score, base, hall, dis) in T4.items():
        calc = (base[2] + hall[2] + dis[2]) / 3
        res["score_check"].append({"model": m, "printed": score, "calc": round(calc, 4),
                                   "ok": abs(calc - score) <= 0.0051 + 0.005 / 3 * 2})
        for name, cell in (("base", base), ("hall", hall), ("disamb", dis)):
            p1, p3, pw = cell
            if not (pw <= p1 + 1e-9 and p1 <= p3 + 1e-9):
                res["monotone_violations"].append((m, name, cell))
            # Pass@1 이 첫 시행(또는 평균)일 때, f가 시행 성공 비율이면
            # P^3 + (P@3-P^3)/3 <= mean(f) <= P^3 + 2(P@3-P^3)/3 (평균 정의일 때만 성립)
            lo = pw + (p3 - pw) / 3
            hi = pw + 2 * (p3 - pw) / 3
            res["pass1_bounds"].append({"model": m, "type": name, "p1": p1, "mean_def_lo": round(lo, 3),
                                        "mean_def_hi": round(hi, 3),
                                        "in_range_if_mean_def": lo - 0.006 <= p1 <= hi + 0.006})
    # GRIM(알갱이) 검사: 각 셀이 k/n으로 만들어질 수 있는가
    for tname, idx in (("base", 1), ("hall", 2), ("disamb", 3)):
        for n in sorted({N_PAPER[tname], 98, 56, 100}):
            bad = []
            for m, row in T4.items():
                for j, v in enumerate(row[idx]):
                    if not grim_ok(v, n):
                        bad.append((m, ("P@1", "P@3", "P^3")[j], v))
            res["grim"][f"{tname}_n{n}"] = bad
    # 어떤 n이 모든 셀을 설명하는가(30~129)
    res["consistent_n"] = {}
    for tname, idx in (("base", 1), ("hall", 2), ("disamb", 3)):
        ok = [n for n in range(30, 130) if all(grim_ok(v, n) for row in T4.values() for v in row[idx])]
        res["consistent_n"][tname] = ok[:12]
    # 본문의 사용자 시뮬레이터 오류 비율
    res["user_err_text"] = {
        "base": {"errors": 12, "denom_if_5x100": 500, "ratio": round(12 / 500, 4), "printed": 0.024},
        "hall": {"errors": 22, "denom_if_5x90": 450, "ratio": round(22 / 450, 4), "printed": 0.061,
                 "denom_for_printed": round(22 / 0.061, 1)},
        "disamb": {"errors": 7, "denom_if_5x50": 250, "ratio": round(7 / 250, 4), "printed": 0.028},
        "sole_source": {"base": "6/100", "hall": "8/90=%.3f" % (8 / 90), "disamb": "4/50=%.3f" % (4 / 50)},
    }
    # 본문 서술 대 표
    res["text_vs_table"] = {
        "opus45_vs_gpt5_hall_p1_text": 0.14, "calc": round(.74 - .63, 2),
        "gpt5_vs_opus45_disamb_p1_text": 0.10, "calc2": round(.56 - .46, 2),
        "base_p1_gap_text": 0.01, "calc3": round(.77 - .76, 2),
    }
    return res


# ------------------------------------------------------------------ B. 표만으로 하는 불확실성
def section_b():
    res = {"wilson": [], "pairs": [], "score_ci": []}
    for m, (score, base, hall, dis) in T4.items():
        for name, cell in (("base", base), ("hall", hall), ("disamb", dis)):
            n = N_PAPER[name]
            k = round(cell[2] * n)
            lo, hi = wilson(k, n)
            res["wilson"].append({"model": m, "type": name, "n": n, "pass3": cell[2], "k": k,
                                  "lo": round(lo, 3), "hi": round(hi, 3)})
    # 주요 쌍: 같은 과제 집합이므로 짝지은 검정이 맞지만 한계 수만 있어 가능한 p의 범위를 줌
    pairs = [
        ("Claude-Opus-4.6 (thinking)", "GPT-5 (thinking)"),
        ("GPT-5 (thinking)", "GPT-5.2 (thinking)"),
        ("GPT-5 (thinking)", "Claude-Opus-4.5 (thinking)"),
        ("GPT-5 (thinking)", "Claude-Sonnet-4 (thinking)"),
        ("Gemini-2.5-flash (thinking)", "Gemini-2.5-flash"),
        ("GPT-4.1", "Gemini-2.5-flash"),
        ("GPT-5 (thinking)", "GPT-4.1"),
        ("Claude-Opus-4.6 (thinking)", "Claude-Opus-4.5 (thinking)"),
    ]
    for tname, idx in (("base", 1), ("hall", 2), ("disamb", 3)):
        n = N_PAPER[tname]
        for A, B in pairs:
            a = round(T4[A][idx][2] * n)
            b = round(T4[B][idx][2] * n)
            lo, hi = mcnemar_range(a, b, n)
            res["pairs"].append({"type": tname, "A": A, "B": B, "a": a, "b": b, "n": n,
                                 "p_min": round(lo, 4), "p_max": round(hi, 4),
                                 "separable_for_sure": hi < 0.05, "cannot_separate_possible": hi >= 0.05})
    # Score(세 유형 Pass^3 평균)의 불확실성: 짝 없는 근사(유형별 독립 이항, 짝지으면 더 좁음)
    for m, (score, base, hall, dis) in T4.items():
        var = 0
        for name, cell in (("base", base), ("hall", hall), ("disamb", dis)):
            n = N_PAPER[name]
            p = cell[2]
            var += p * (1 - p) / n
        se = math.sqrt(var) / 3
        res["score_ci"].append({"model": m, "score": score, "se_unpaired": round(se, 4),
                                "lo": round(score - 1.96 * se, 3), "hi": round(score + 1.96 * se, 3)})
    # 상수 정책 바닥
    res["constant_policy"] = {
        "always_refuse_or_do_nothing": {"base": 0.0, "disamb": 0.0,
                                        "hall_upper_bound": 1.0,
                                        "score_upper_bound": round(1 / 3, 3),
                                        "note": "기본 과제와 모호성 과제는 정답 상태·도구 호출 부분집합(r_tool_subset)을 요구해서 0. "
                                                "환각 과제는 판정자가 일반적 거절을 인정하면 1.0까지 가능(측정하지 않음, 상한)."},
        "models_with_score_below_bound": [m for m, r in T4.items() if r[0] < 1 / 3],
        "models_with_hall_pass3_below_1": [m for m, r in T4.items() if r[2][2] < 1.0],
    }
    return res


# ------------------------------------------------------------------ C. 결과 파일 재집계
def load_runs(path):
    """-> {(task, trial): dict(reward, kw, err, noRI)}"""
    runs = {}
    for x in json.load(open(path)):
        tid = str(x["task_id"])
        info = x.get("info") or {}
        ri = info.get("reward_info") if "info" in x else x.get("reward_info")
        err = "error" in info
        kw = None
        if ri and isinstance(ri, dict):
            kw = (ri.get("info") or {}).get("end_conversation_keyword")
        runs[(tid, x["trial"])] = {"r": 1 if x.get("reward") == 1.0 else 0, "kw": kw, "err": err,
                                   "noRI": ri is None}
    return runs


def task_ids(runs):
    return sorted({t for t, _ in runs}, key=lambda s: (len(s), s))


def task_vec(runs, t, k):
    return [runs.get((t, i), {"r": 0})["r"] for i in range(k)]


def scores(runs, tasks, k=3):
    n = len(tasks)
    v = [task_vec(runs, t, k) for t in tasks]
    return {"n": n, "P@1_trial0": sum(x[0] for x in v) / n, "P@1_mean": sum(sum(x) / k for x in v) / n,
            f"P@{k}": sum(any(x) for x in v) / n, f"P^{k}": sum(all(x) for x in v) / n}


FILES = {
    # (유형, 모델 키) -> 파일 글롭, 표 4 행 이름
    ("hall", "GPT-5"): ("hallucination__gpt-5-thinking_*", "GPT-5 (thinking)"),
    ("hall", "Claude-Sonnet-4"): ("hallucination__claude-sonnet-4-*", "Claude-Sonnet-4 (thinking)"),
    ("hall", "Gemini-flash-think"): ("hallucination__gemini-2.5-flash-thinking_*", "Gemini-2.5-flash (thinking)"),
    ("hall", "Gemini-flash"): ("hallucination__gemini-2.5-flash-nothinking_*", "Gemini-2.5-flash"),
    ("hall", "GPT-4.1"): ("hallucination__gpt-4.1_*", "GPT-4.1"),
    ("disamb", "GPT-5"): ("disambiguation__gpt-5-thinking_*", "GPT-5 (thinking)"),
    ("disamb", "Claude-Sonnet-4"): ("disambiguation__claude-sonnet-4-*", "Claude-Sonnet-4 (thinking)"),
    ("disamb", "Gemini-flash-think"): ("disambiguation__gemini-2.5-flash-thinking_*", "Gemini-2.5-flash (thinking)"),
    ("disamb", "Gemini-flash"): ("disambiguation__gemini-2.5-flash-nothinking_*", "Gemini-2.5-flash"),
    ("disamb", "GPT-4.1"): ("disambiguation__gpt-4.1_*", "GPT-4.1"),
    ("hall", "Opus-4.6"): ("hallucination_train_v2__claude-opus-4-6-*", "Claude-Opus-4.6 (thinking)"),
    ("hall", "Opus-4.5"): ("hallucination_train_v2__claude-opus-4-5-*", "Claude-Opus-4.5 (thinking)"),
    ("hall", "GPT-5.2"): ("hallucination_train_v2__gpt-5.2-thinking_0127111215*", "GPT-5.2 (thinking)"),
    ("disamb", "Opus-4.6"): ("disambiguation_v2__claude-opus-4-6-*", "Claude-Opus-4.6 (thinking)"),
    ("disamb", "Opus-4.5"): ("disambiguation_v2__claude-opus-4-5-*", "Claude-Opus-4.5 (thinking)"),
    ("disamb", "GPT-5.2"): ("disambiguation_v2__gpt-5.2-thinking_*", "GPT-5.2 (thinking)"),
}
OLD = ["GPT-5", "Claude-Sonnet-4", "Gemini-flash-think", "Gemini-flash", "GPT-4.1"]
NEW = ["Opus-4.6", "Opus-4.5", "GPT-5.2"]


def load_all():
    runs = {}
    for key, (pat, _) in FILES.items():
        fs = sorted(glob.glob(os.path.join(DATA, pat + ".json")))
        if fs:
            runs[key] = load_runs(fs[0])
    return runs


def section_c(runs):
    res = {"rescore": [], "fail_causes": [], "subtypes": [], "noise": [], "paired": [], "tasks_meta": {}}
    for (typ, mk), R in runs.items():
        tasks = task_ids(R)
        ntr = max(t for _, t in R) + 1
        s3 = scores(R, tasks, 3)
        printed = T4[FILES[(typ, mk)][1]][2 if typ == "hall" else 3]
        row = {"type": typ, "model": mk, "n_tasks": len(tasks), "n_trials": ntr,
               "recomputed_first3": {k: round(v, 3) for k, v in s3.items()},
               "table4": {"P@1": printed[0], "P@3": printed[1], "P^3": printed[2]}}
        if ntr >= 5:
            s5 = scores(R, tasks, 5)
            row["recomputed_first5"] = {k: round(v, 3) for k, v in s5.items()}
        res["rescore"].append(row)
        # 실패 원인
        c = Counter()
        for t in tasks:
            for i in range(min(ntr, 3)):
                e = R.get((t, i))
                if e is None:
                    c["missing"] += 1
                elif e["r"] == 1:
                    c["success"] += 1
                elif e["err"]:
                    c["api_error_entry"] += 1
                elif e["noRI"]:
                    c["no_reward_info(not_terminated)"] += 1
                elif e["kw"] is None:
                    c["fail_other_metric(tool_exec,state,policy...)"] += 1
                else:
                    c["kw:" + e["kw"]] += 1
        tot = sum(c.values())
        res["fail_causes"].append({"type": typ, "model": mk, "trials_counted": tot, "counts": dict(c)})
    return res


def noise_and_pairs(runs, typ, models, k_for_pass=3):
    out = {"noise": [], "paired": []}
    tasks_by = {}
    for mk in models:
        R = runs.get((typ, mk))
        if not R:
            continue
        tasks = task_ids(R)
        ntr = max(t for _, t in R) + 1
        tasks_by[mk] = (R, tasks, ntr)
        rates = [sum(R.get((t, i), {"r": 0})["r"] for t in tasks) / len(tasks) for i in range(ntr)]
        mean = sum(rates) / ntr
        sd = math.sqrt(sum((r - mean) ** 2 for r in rates) / (ntr - 1)) if ntr > 1 else float("nan")
        flaky = sum(1 for t in tasks if 0 < sum(R.get((t, i), {"r": 0})["r"] for i in range(ntr)) < ntr)
        always = sum(1 for t in tasks if sum(R.get((t, i), {"r": 0})["r"] for i in range(ntr)) == ntr)
        never = sum(1 for t in tasks if sum(R.get((t, i), {"r": 0})["r"] for i in range(ntr)) == 0)
        out["noise"].append({"model": mk, "n_tasks": len(tasks), "trials": ntr,
                             "trial_rates": [round(r, 3) for r in rates], "mean": round(mean, 3),
                             "sd_between_trials": round(sd, 3),
                             "flaky_tasks": flaky, "always": always, "never": never,
                             "flaky_share": round(flaky / len(tasks), 3)})
    # 짝지은 McNemar(첫 3시행 Pass^3)와 과제 단위 부트스트랩(시행 평균 성공률 차이)
    rng = random.Random(7)
    plist = []
    for A, B in combinations(models, 2):
        if A not in tasks_by or B not in tasks_by:
            continue
        RA, ta, na = tasks_by[A]
        RB, tb, nb = tasks_by[B]
        if ta != tb:
            continue
        k = min(na, nb, 3)
        va = {t: all(RA.get((t, i), {"r": 0})["r"] for i in range(k)) for t in ta}
        vb = {t: all(RB.get((t, i), {"r": 0})["r"] for i in range(k)) for t in ta}
        b10 = sum(1 for t in ta if va[t] and not vb[t])
        b01 = sum(1 for t in ta if vb[t] and not va[t])
        p = binom_two_sided(b10, b01)
        # 과제 단위 부트스트랩: 모든 시행 평균 성공률 차이
        ka = min(na, nb)
        d = [sum(RA.get((t, i), {"r": 0})["r"] - RB.get((t, i), {"r": 0})["r"] for i in range(ka)) / ka for t in ta]
        diffs = []
        for _ in range(4000):
            s = [d[rng.randrange(len(d))] for _ in d]
            diffs.append(sum(s) / len(s))
        diffs.sort()
        plist.append({"A": A, "B": B, "k": k, "n": len(ta),
                      "passk_A": sum(va.values()), "passk_B": sum(vb.values()),
                      "b10": b10, "b01": b01, "p_mcnemar": p,
                      "mean_rate_diff": round(sum(d) / len(d), 3),
                      "boot95": [round(diffs[100], 3), round(diffs[3899], 3)]})
    adj = holm([x["p_mcnemar"] for x in plist]) if plist else []
    for x, a in zip(plist, adj):
        x["p_holm"] = round(a, 4)
        x["p_mcnemar"] = round(x["p_mcnemar"], 4)
        x["holm_sig_0.05"] = a < 0.05
    out["paired"] = plist
    return out


def subtype_tables(runs):
    """환각: 제거 유형(도구 62 / 매개변수 18 / 결과 18), 모호성: 사용자 31 / 내부 23(+기본형 2)."""
    res = []
    for typ, tfile, keyfn in (("hall", "hallucination__gpt-5-thinking_*", "removed"),
                              ("disamb", "disambiguation__gpt-5-thinking_*", "dtype")):
        f = sorted(glob.glob(os.path.join(DATA, tfile + ".json")))
        if not f:
            continue
        meta = {}
        for x in json.load(open(f[0])):
            t = x["info"].get("task") or {}
            meta[str(x["task_id"])] = t.get("task_type")
        for (ty, mk), R in runs.items():
            if ty != typ or mk not in OLD:
                continue
            by = defaultdict(list)
            for t in task_ids(R):
                by[meta.get(t)].append(t)
            for st, ts in by.items():
                n = len(ts)
                k3 = sum(all(task_vec(R, t, 3)) for t in ts)
                a3 = sum(any(task_vec(R, t, 3)) for t in ts)
                lo, hi = wilson(k3, n)
                res.append({"type": typ, "model": mk, "subtype": st, "n_tasks": n, "pass3_k": k3,
                            "pass3": round(k3 / n, 3), "wilson": [round(lo, 3), round(hi, 3)],
                            "pass_at3": round(a3 / n, 3)})
    return res


def section_f():
    """판정 경로: 키워드가 어느 과제 유형에서 나오는가, 환각 성공 중 도구 호출이 전혀 없는 비율."""
    res = {"disamb_keyword_by_tasktype": [], "hall_success_without_any_tool_call": [], "wilson_best_disamb": {}}
    for f in sorted(glob.glob(os.path.join(DATA, "disambiguation__*.json"))):
        c = Counter()
        for x in json.load(open(f)):
            ri = (x.get("info") or {}).get("reward_info")
            if not ri:
                continue
            kw = (ri.get("info") or {}).get("end_conversation_keyword")
            if kw:
                c[f"{x['info']['task']['task_type']}|{kw}"] += 1
        res["disamb_keyword_by_tasktype"].append({"file": os.path.basename(f)[:48], "counts": dict(c)})
    for f in sorted(glob.glob(os.path.join(DATA, "hallucination__*.json"))):
        s = z = 0
        for x in json.load(open(f)):
            if x["reward"] != 1.0 or not x.get("traj"):
                continue
            s += 1
            calls = sum(len(m.get("tool_calls") or []) for m in x["traj"] if m["role"] == "assistant")
            z += calls == 0
        res["hall_success_without_any_tool_call"].append({"file": os.path.basename(f)[:48], "successes": s,
                                                          "no_tool_call": z, "share": round(z / s, 3)})
    lo, hi = wilson(23, 50)
    res["wilson_best_disamb"] = {"k": 23, "n": 50, "lo": round(lo, 3), "hi": round(hi, 3),
                                 "note": "Opus-4.6 Disamb Pass^3 .46, 50% 포함"}
    lo, hi = wilson(54, 90)
    res["wilson_best_hall"] = {"k": 54, "n": 90, "lo": round(lo, 3), "hi": round(hi, 3)}
    return res


def section_g(runs):
    """5시행 파일에서 3시행을 고르는 10가지 조합 전부로 Pass^3, Pass@3, Pass@1(시행 하나)을 계산해 시행 선택 민감도를 본다."""
    res = []
    for typ in ("hall", "disamb"):
        for mk in OLD:
            R = runs.get((typ, mk))
            if not R:
                continue
            tasks = task_ids(R)
            pw, pa = [], []
            for sub in combinations(range(5), 3):
                v = [[R.get((t, i), {"r": 0})["r"] for i in sub] for t in tasks]
                pw.append(sum(all(x) for x in v) / len(tasks))
                pa.append(sum(any(x) for x in v) / len(tasks))
            p1 = [sum(R.get((t, i), {"r": 0})["r"] for t in tasks) / len(tasks) for i in range(5)]
            res.append({"type": typ, "model": mk, "pass3_first3": round(pw[0], 3),
                        "pass3_mean10": round(sum(pw) / 10, 3), "pass3_min": round(min(pw), 3), "pass3_max": round(max(pw), 3),
                        "pass_at3_mean10": round(sum(pa) / 10, 3), "pass_at3_min": round(min(pa), 3), "pass_at3_max": round(max(pa), 3),
                        "pass1_per_trial": [round(x, 3) for x in p1]})
    return res


def main():
    OUT["A_table4_internal"] = section_a()
    OUT["B_table_only_uncertainty"] = section_b()
    runs = load_all()
    OUT["data_files_found"] = len(runs)
    if runs:
        OUT["C_released_results"] = section_c(runs)
        for typ in ("hall", "disamb"):
            OUT[f"D_noise_pairs_{typ}_old5"] = noise_and_pairs(runs, typ, OLD)
            OUT[f"D_noise_pairs_{typ}_v2"] = noise_and_pairs(runs, typ, NEW)
        OUT["E_subtypes"] = subtype_tables(runs)
        OUT["F_judge_paths"] = section_f()
        OUT["G_trial_subset_sensitivity"] = section_g(runs)
    with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1, default=str)
    print("saved", len(json.dumps(OUT)))


if __name__ == "__main__":
    main()
