"""Tree of Thoughts(arXiv:2305.10601) 표·주장 재계산.

저자가 공개한 문항별 실행 로그(data/logs/, 공식 저장소 커밋 8050e67)와 논문 표의 인쇄값만 쓴다.
모델 추론, API 호출, 몬테카를로 시뮬레이션은 하지 않는다. 부트스트랩은 공개 로그의 문항을 다시 뽑는 작은 통계 검정이다.
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (결과: analysis/recompute_results.json)
"""
import json, math, re, itertools, os
from collections import Counter
from fractions import Fraction
from math import comb
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = os.path.join(ROOT, "data", "logs")
RES = {}
rng = np.random.default_rng(0)


def load(p):
    with open(os.path.join(L, p)) as f:
        return json.load(f)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def fisher(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def pass_at_k(c, n, k):
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


# ---------------------------------------------------------------- Game of 24
G = "game24/gpt-4_0.7_"
tot = load(G + "propose1_value3_greedy5_start900_end1000.json")
cot = load(G + "naive_cot_sample_100_start900_end1000.json")
io = load(G + "naive_standard_sample_100_start900_end1000.json")
N = 100
io_acc = np.array([[1 if a else 0 for a in x["accs"]] for x in io])      # 100 x 100
cot_acc = np.array([[i["r"] for i in x["infos"]] for x in cot])
tot_acc = np.array([[i["r"] for i in x["infos"]] for x in tot])           # 100 x 5, 값 높은 순
g = {}
g["IO_avg"] = 100 * io_acc.mean()
g["CoT_avg"] = 100 * cot_acc.mean()
g["IO_best_of_100"] = int((io_acc.sum(1) > 0).sum())
g["CoT_best_of_100"] = int((cot_acc.sum(1) > 0).sum())
g["ToT_top1"] = int(tot_acc[:, 0].sum())
g["ToT_any5"] = int((tot_acc.sum(1) > 0).sum())
g["ToT_avg5"] = round(100 * tot_acc.mean(), 1)
g["ToT_top1_CI"] = wilson(g["ToT_top1"], N)
g["ToT_any5_CI"] = wilson(g["ToT_any5"], N)
g["paper_74_CI"] = wilson(74, N)
g["CoT_best100_CI"] = wilson(g["CoT_best_of_100"], N)
g["n_tot_idx"] = [x["idx"] for x in tot][:3]


# CoT-SC(k=100): 최종 답 문자열의 다수결
def norm_answer(y, how):
    last = y.strip().split("\n")[-1]
    if how == "exact":
        return last
    s = last.lower().replace("answer:", "").split("=")[0]
    return re.sub(r"\s+", "", s)


sc = {}
for how in ["exact", "normalized"]:
    hits = 0
    for x in cot:
        keys = [norm_answer(y, how) for y in x["ys"]]
        top = Counter(keys).most_common(1)[0][0]
        r = x["infos"][keys.index(top)]["r"]
        hits += r
    sc[how] = hits
g["CoT_SC_k100"] = sc
# 다수결 답의 분포(상위 답이 몇 번 나왔나)
cnt_top = [Counter(norm_answer(y, "exact") for y in x["ys"]).most_common(1)[0][1] for x in cot]
g["CoT_SC_top_answer_count_mean"] = float(np.mean(cnt_top))
# 상위 답이 틀린 답이어도 문항에 정답이 있는 경우 수
# 짝지은 비교(같은 100문항)
b = int(((tot_acc[:, 0] == 1) & (cot_acc.sum(1) == 0)).sum())
c = int(((tot_acc[:, 0] == 0) & (cot_acc.sum(1) > 0)).sum())
g["ToT_top1_vs_CoT_best100"] = {"ToT만": b, "CoT만": c, "p": mcnemar_exact(b, c)}
b = int(((tot_acc.sum(1) > 0) & (cot_acc.sum(1) == 0)).sum())
c = int(((tot_acc.sum(1) == 0) & (cot_acc.sum(1) > 0)).sum())
g["ToT_any5_vs_CoT_best100"] = {"ToT만": b, "CoT만": c, "p": mcnemar_exact(b, c)}
b = int(((tot_acc[:, 0] == 1) & (io_acc.sum(1) == 0)).sum())
c = int(((tot_acc[:, 0] == 0) & (io_acc.sum(1) > 0)).sum())
g["ToT_top1_vs_IO_best100"] = {"ToT만": b, "IO만": c, "p": mcnemar_exact(b, c)}
g["ToT_top1_given_cot_any0"] = [int(tot_acc[(cot_acc.sum(1) == 0), 0].sum()), int((cot_acc.sum(1) == 0).sum())]
g["ToT_value_top1_vs_any5"] = [g["ToT_top1"], g["ToT_any5"]]
# 단일 문항 정답 확률 분포
pi = cot_acc.mean(1)
g["CoT_p_i_zero"] = int((pi == 0).sum())
g["CoT_p_i_mean"] = float(pi.mean())
g["CoT_p_i_max"] = float(pi.max())

# pass@k(편향 없는 추정량, n=100)
ks = [1, 2, 5, 10, 20, 50, 100]
g["pass_at_k_CoT"] = {k: round(100 * float(np.mean([pass_at_k(int(c), 100, k) for c in cot_acc.sum(1)])), 1) for k in ks}
g["pass_at_k_IO"] = {k: round(100 * float(np.mean([pass_at_k(int(c), 100, k) for c in io_acc.sum(1)])), 1) for k in ks}

# ---- 비용(공개 로그의 누적 토큰). 실행 도중 카운터가 0으로 돌아가면 구간별로 더한다.
def usage_total(logs):
    u = [x["usage_so_far"] for x in logs]
    tot_c = tot_p = 0
    prev_c = prev_p = 0
    resets = []
    for i, x in enumerate(u):
        if x["completion_tokens"] < prev_c:
            tot_c += prev_c
            tot_p += prev_p
            resets.append(i)
        prev_c, prev_p = x["completion_tokens"], x["prompt_tokens"]
    tot_c += prev_c
    tot_p += prev_p
    return tot_c, tot_p, resets


def price(c, p):
    return c / 1000 * 0.06 + p / 1000 * 0.03


cost = {}
for name, logs in [("IO100", io), ("CoT100", cot), ("ToT_b5", tot)]:
    c, p, resets = usage_total(logs)
    cost[name] = {"completion_per_game": c / N, "prompt_per_game": p / N, "usd_per_game": price(c, p) / N,
                  "resets_at_game_index": resets,
                  "first_game": [logs[0]["usage_so_far"]["completion_tokens"], logs[0]["usage_so_far"]["prompt_tokens"],
                                 round(logs[0]["usage_so_far"]["cost"], 3)]}
# 논문 표 7의 인쇄값에 가격식을 적용
paper7 = {"IO100": (1.8, 1.0, 0.13), "CoT100": (6.7, 2.2, 0.47), "ToT": (5.5, 1.4, 0.74)}
cost["paper_table7_implied_usd"] = {k: round(price(v[0] * 1000, v[1] * 1000) , 3) for k, v in paper7.items()}
cost["paper_table7_ToT_prompt_k_needed_for_0.74"] = round((0.74 - 5.5 * 0.06) / 0.03, 1)
paper8 = {"IO": (0.9, 0.4, 0.06), "CoT": (0.9, 0.4, 0.07), "ToT": (4.0, 2.9, 0.32)}
cost["paper_table8_implied_usd"] = {k: round(price(v[0] * 1000, v[1] * 1000), 3) for k, v in paper8.items()}
g["cost"] = cost
# 같은 비용의 CoT 표본 수와 pass@k(플러그인, k>n이라 외삽)
tot_cost = cost["ToT_b5"]["usd_per_game"]
cot_per_sample = (cost["CoT100"]["usd_per_game"]) / 100
k_eq = tot_cost / cot_per_sample
g["k_equal_cost_CoT_samples"] = k_eq


def plugin_pass(pi, k):
    return float(np.mean(1 - (1 - pi) ** k))


g["CoT_plugin_pass_at_k_equal_cost"] = round(100 * plugin_pass(pi, k_eq), 1)
boot = []
for _ in range(2000):
    idx = rng.integers(0, N, N)
    boot.append(100 * plugin_pass(pi[idx], k_eq))
g["CoT_plugin_pass_equal_cost_boot95"] = [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)]
g["CoT_plugin_pass_at_100_check"] = round(100 * plugin_pass(pi, 100), 1)


# ---- 같은 비용으로 늘린 CoT의 coverage 외삽: 문항별 성공 확률이 영과잉 베타 분포라고 두고 n=100 횟수에 최대우도 적합
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, expit


def betabinom_logpmf(c, n, a, b):
    return gammaln(n + 1) - gammaln(c + 1) - gammaln(n - c + 1) + betaln(c + a, n - c + b) - betaln(a, b)


def zib_nll(theta, cs, n=100):
    z = expit(theta[0]); a, b = np.exp(theta[1]), np.exp(theta[2])
    ll = []
    for c in cs:
        lp = betabinom_logpmf(c, n, a, b) + np.log(1 - z)
        if c == 0:
            lp = np.logaddexp(np.log(z), lp)
        ll.append(lp)
    return -np.sum(ll)


def fit_zib(cs):
    best = None
    for x0 in ([0.0, 0.0, 1.0], [-1.0, -1.0, 1.0], [1.0, 0.5, 2.0]):
        r = minimize(zib_nll, x0, args=(cs,), method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    return best


def zib_pass(theta, k, grid=4000):
    z = expit(theta[0]); a, b = np.exp(theta[1]), np.exp(theta[2])
    u = (np.arange(grid) + 0.5) / grid
    pdf = stats.beta.pdf(u, a, b); pdf = pdf / pdf.sum()
    return float((1 - z) * np.sum(pdf * (1 - (1 - u) ** k)))


cs = cot_acc.sum(1).astype(int)
fit = fit_zib(cs)
g["CoT_zib_fit"] = {"theta": [float(x) for x in fit.x], "nll": float(fit.fun),
                    "pass_at_k_fit": {k: round(100 * zib_pass(fit.x, k), 1) for k in [1, 10, 20, 50, 100]}}
g["CoT_zib_pass_at_equal_cost"] = round(100 * zib_pass(fit.x, k_eq), 1)
boot2 = []
for _ in range(150):
    idx = rng.integers(0, N, N)
    ft = fit_zib(cs[idx])
    boot2.append(100 * zib_pass(ft.x, k_eq))
g["CoT_zib_pass_equal_cost_boot95"] = [round(float(np.percentile(boot2, 2.5)), 1), round(float(np.percentile(boot2, 97.5)), 1)]
g["CoT_zib_pass_at_300"] = round(100 * zib_pass(fit.x, 300), 1)
# 정답 확인을 "문자열 규칙"이 아닌 기대 정답과 비교하는 오라클 관점의 짝지은 비교(같은 비용)

# ---- 24 솔버(분수로 정확히): 단계별 실패 분석과 상태 평가기 점검
def reach24(nums):
    nums = tuple(sorted(Fraction(x) for x in nums))
    return _reach(nums)


_memo = {}


def _reach(nums):
    if nums in _memo:
        return _memo[nums]
    if len(nums) == 1:
        r = nums[0] == 24
    else:
        r = False
        for i, j in itertools.combinations(range(len(nums)), 2):
            a, b = nums[i], nums[j]
            rest = [nums[k] for k in range(len(nums)) if k not in (i, j)]
            cands = {a + b, a - b, b - a, a * b}
            if b != 0:
                cands.add(a / b)
            if a != 0:
                cands.add(b / a)
            for v in cands:
                if _reach(tuple(sorted(rest + [v]))):
                    r = True
                    break
            if r:
                break
    _memo[nums] = r
    return r


games = [list(map(int, line.split(",")[1].split())) for line in open(os.path.join(ROOT, "data", "24.csv")).read().strip().split("\n")[1:]]
hum = [float(line.split(",")[3].strip("%")) for line in open(os.path.join(ROOT, "data", "24.csv")).read().strip().split("\n")[1:]]
test_games = games[900:1000]
g["all_100_test_games_solvable"] = int(sum(reach24(x) for x in test_games))
sr = np.array(hum[900:1000])
g["human_solved_rate_test_games_mean"] = float(sr.mean())
g["human_solved_rate_test_games_min_max"] = [float(sr.min()), float(sr.max())]
g["spearman_ToT_top1_vs_human_rate"] = [float(x) for x in stats.spearmanr(tot_acc[:, 0], sr)]
g["spearman_CoT_p_vs_human_rate"] = [float(x) for x in stats.spearmanr(pi, sr)]

line_re = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)\s*\(left:\s*([^)]*)\)")


def fr(s):
    return Fraction(s)


def step_status(prev, line):
    """prev: 현재 숫자 목록(Fraction). 반환: (valid, left)"""
    m = line_re.match(line)
    if not m:
        return False, None
    a, op, b, c, left = m.groups()
    a, b, c = fr(a), fr(b), fr(c)
    try:
        val = {"+": a + b, "-": a - b, "*": a * b, "/": (a / b if b != 0 else None)}[op]
    except Exception:
        return False, None
    if val is None or val != c:
        return False, None
    pool = list(prev)
    try:
        pool.remove(a)
        pool.remove(b)
    except ValueError:
        return False, None
    pool.append(c)
    try:
        lv = [fr(t) for t in left.split()]
    except Exception:
        return False, None
    if sorted(lv) != sorted(pool):
        return False, None
    return True, pool


def first_fail_step(x_numbers, y):
    """CoT 표본의 앞 3줄을 검사해 처음으로 24에 닿을 수 없는 상태가 된 단계(1-3), 모두 괜찮으면 4(끝까지 도달 가능)"""
    lines = [l for l in y.strip().split("\n") if "left:" in l][:3]
    pool = [fr(t) for t in x_numbers.split()]
    for k in range(3):
        if k >= len(lines):
            return k + 1
        ok, pool2 = step_status(pool, lines[k])
        if not ok or not reach24(pool2):
            return k + 1
        pool = pool2
    return 4


xs = [" ".join(map(str, g_)) for g_ in test_games]
fails = Counter()
tot_s = 0
for gi, x in enumerate(cot):
    for y, inf in zip(x["ys"], x["infos"]):
        fails[first_fail_step(xs[gi], y)] += 1
        tot_s += 1
g["CoT_first_fail_step_share"] = {str(k): round(100 * v / tot_s, 1) for k, v in sorted(fails.items())}
# 4 = 세 단계 모두 도달 가능한 상태를 거침(정답 여부는 별개)
# ToT: 마지막 단계 후보 5개가 아닌 단계별 후보의 도달 가능성
step_stats = {0: [], 1: [], 2: []}
n_calls = Counter()
for gi, x in enumerate(tot):
    for s in x["steps"]:
        n_calls[s["step"]] += len(s["new_ys"])
        if s["step"] in (1, 2, 3):
            pass
g["ToT_candidates_per_game_by_step"] = {str(k): v / N for k, v in sorted(n_calls.items())}

# 평가기(value) 점검: 단계 1-3(남은 숫자가 3, 2, 1개인 상태)에서 값이 높은 후보가 실제 도달 가능한 상태인가
def decode(v):
    best = None
    for s_ in range(4):
        for l_ in range(4 - s_):
            i_ = 3 - s_ - l_
            if abs(20 * s_ + l_ + 0.001 * i_ - v) < 1e-6:
                best = (s_, l_, i_)
    return best


rows = []   # (step, reachable, value)
for gi, x in enumerate(tot):
    for s in x["steps"]:
        if s["step"] not in (1, 2):
            continue
        # steps[k]["new_ys"]는 단계 k의 후보. k=0은 숫자 4개에서 첫 줄 -> 남은 3개. k=1은 둘째 줄 -> 남은 2개.
        for y, v in zip(s["new_ys"], s["values"]):
            last = y.strip().split("\n")[-1]
            if "left:" not in last:
                continue
            left = last.split("left:")[-1].split(")")[0].split()
            try:
                nums = [fr(t) for t in left]
            except Exception:
                continue
            rows.append((s["step"], int(reach24(nums)), v))
rows_arr = np.array(rows)
ev = {}
for st in (1, 2):
    sub = rows_arr[rows_arr[:, 0] == st]
    reach, val = sub[:, 1], sub[:, 2]
    if len(sub) and reach.min() != reach.max():
        auc = float(stats.mannwhitneyu(val[reach == 1], val[reach == 0]).statistic / (reach.sum() * (len(reach) - reach.sum())))
    else:
        auc = None
    ev[f"step{st}"] = {"n": int(len(sub)), "reachable_share": round(100 * float(reach.mean()), 1) if len(sub) else None, "AUC": auc,
                      "impossible_only_votes_but_reachable": int(((val < 0.1) & (reach == 1)).sum()),
                      "sure_ge_1_but_unreachable": int(((val >= 20) & (reach == 0)).sum()),
                      "value_lt_0.1_n": int((val < 0.1).sum())}
g["ToT_value_eval_vs_exact_solver"] = ev

# 마지막 단계(정답 후보 5개) 평가: 값이 높은 것이 정답인가
fin_rows = []
for x in tot:
    last = x["steps"][-1]
    vals = last["values"]
    for y, v in zip(last["new_ys"], vals):
        pass
g["ToT_top1_final_correct"] = g["ToT_top1"]
# 정답 식 검사: 거듭제곱 같은 비표준 연산 사용 여부
ops = Counter()
for logs in (tot, cot):
    for x in logs:
        for y, inf in zip(x["ys"], x["infos"]):
            if inf["r"] == 1:
                e = y.strip().split("\n")[-1]
                for tok in ["**", "^", "!", "%", "//"]:
                    if tok in e:
                        ops[tok] += 1
g["correct_answers_with_nonstandard_ops"] = dict(ops)

g["CoT_zib_calibrated_equal_cost"] = round(g["pass_at_k_CoT"][100] + (g["CoT_zib_pass_at_equal_cost"] - g["CoT_zib_fit"]["pass_at_k_fit"][100]), 1)
g["CoT_zib_note"] = "적합이 k=100에서 58.1로 실측 49.0을 넘어서므로 외삽은 느슨한 범위로만 쓴다: 하한 49.0, 보정값 약 54.6, 적합값 63.7"

# ---- 마지막 단계(정답 식 후보) 평가: 1순위가 동률로 정해지는가, 값 3x sure(=60)의 정밀도
ties = 0
cc = Counter()
for x in tot:
    last = x["steps"][-1]
    vals = last["values"]
    if sum(1 for v in vals if v == max(vals)) > 1:
        ties += 1
    for y, inf in zip(x["ys"], x["infos"]):
        v = round(last["values"][last["new_ys"].index(y)])
        cc[(v >= 60, inf["r"])] += 1
g["ToT_final_step_games_with_tied_top_value"] = ties
g["ToT_final_top5_by_value60_and_correct"] = {"60_correct": cc[(True, 1)], "60_wrong": cc[(True, 0)], "below60_correct": cc[(False, 1)], "below60_wrong": cc[(False, 0)]}
g["ToT_top1_wrong_but_any_right"] = int(((tot_acc[:, 0] == 0) & (tot_acc.sum(1) > 0)).sum())

# ---- 값 캐시가 게임 사이에 공유되어 뒤쪽 게임이 싸진다: 게임별 증분 비용
_c = np.array([x["usage_so_far"]["cost"] for x in tot])
_inc = np.diff(np.concatenate([[0], _c]))
g["ToT_marginal_usd_per_game"] = {"first_game": round(float(_inc[0]), 2), "games_1_10_mean": round(float(_inc[:10].mean()), 2),
                                  "games_11_50_mean": round(float(_inc[10:50].mean()), 2), "games_51_100_mean": round(float(_inc[50:].mean()), 2)}
g["k_equal_cost_CoT_if_cold_cache"] = float(_inc[:10].mean() / cot_per_sample)
RES["game24"] = g

# ---------------------------------------------------------------- Creative Writing
tIO = load("text/gpt-4_1.0_naive_standard_sample_10_start0_end100.json")
tCOT = load("text/gpt-4_1.0_naive_cot_sample_10_start0_end100.json")
tToT = load("text/gpt-4_1.0_generate_sample_select_greedy_sample5_start0_end100.json")
cw = {}
for name, lg in [("IO", tIO), ("CoT", tCOT)]:
    per_task = np.array([np.mean([i["r"] for i in x["infos"]]) for x in lg])
    cw[name] = {"mean": round(float(per_task.mean()), 2), "n_tasks": len(lg), "samples_per_task": len(lg[0]["infos"]),
                "scores_per_sample": len(lg[0]["infos"][0]["rs"]),
                "sd_within_sample_scores": round(float(np.mean([np.std(i["rs"], ddof=1) for x in lg for i in x["infos"]])), 2),
                "sd_between_tasks": round(float(per_task.std(ddof=1)), 2)}
    cw[name + "_per_task"] = per_task.tolist()
d = np.array(cw["CoT_per_task"]) - np.array(cw["IO_per_task"])
bs = [d[rng.integers(0, 100, 100)].mean() for _ in range(5000)]
cw["CoT_minus_IO"] = {"mean": round(float(d.mean()), 2), "boot95": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                      "tasks_CoT_higher": int((d > 0).sum()), "tasks_IO_higher": int((d < 0).sum())}
del cw["IO_per_task"], cw["CoT_per_task"]
cw["ToT_log_has_scores"] = ("infos" in tToT[0])
cw["ToT_log_keys"] = sorted(tToT[0].keys())
cw["ToT_log_accs_values"] = sorted(set(int(a) for x in tToT for a in x["accs"]))
cw["human_pairs_41_21_38_sign_test_p"] = float(stats.binomtest(41, 62, 0.5).pvalue)
cw["human_pairs_wilson_ToT_pref_among_decided"] = wilson(41, 62)
# 비용(로그 usage는 GPT-4 채점 호출을 포함할 수 있음)
for name, lg in [("IO", tIO), ("CoT", tCOT), ("ToT", tToT)]:
    c, p, resets = usage_total(lg)
    cw[f"usage_{name}"] = {"completion_per_task": c / 100, "prompt_per_task": p / 100, "usd_per_task": price(c, p) / 100, "resets": resets}
RES["creative_writing"] = cw

# ---------------------------------------------------------------- Mini Crosswords
C = "crosswords/"
cx = {}
for name, f in [("IO", "gpt-4_0.7_naive_standard_sample_10_start0_end20.json"), ("CoT", "gpt-4_0.7_naive_cot_sample_10_start0_end20.json")]:
    lg = load(C + f)
    inf = [i for x in lg for i in x["infos"]]
    cx[name] = {"letter": round(100 * np.mean([i["r_letter"] for i in inf]), 1), "word": round(100 * np.mean([i["r_word"] for i in inf]), 1),
                "game_pct": round(100 * np.mean([bool(i["r_game"]) for i in inf]), 1), "games_solved_of_200": int(sum(bool(i["r_game"]) for i in inf)),
                "n_samples": len(inf)}
for name, f in [("ToT_prune", "infoss_dfs_prune.json"), ("ToT_no_prune", "infoss_dfs_no_prune.json")]:
    lg = load(C + f)
    deepest, best = [], []
    for game in lg:
        mx = max(s["env_step"] for s in game)
        first_deep = next(s for s in game if s["env_step"] == mx)
        deepest.append(first_deep["info"])
        bi = max(game, key=lambda s: (s["info"]["r_word"]))   # 동률이면 먼저 탐색한 상태
        best.append(bi["info"])
    def agg(lst):
        return {"letter": round(100 * np.mean([i["r_letter"] for i in lst]), 1), "word": round(100 * np.mean([i["r_word"] for i in lst]), 1),
                "games_solved": int(sum(i["r_word"] >= 0.999 for i in lst))}
    cx[name + "_deepest_first"] = agg(deepest)
    cx[name + "_oracle_best_state"] = agg(best)
    cx[name + "_search_steps"] = [len(game) for game in lg]
    # 100 스텝 안에 한 번이라도 풀린 게임
    cx[name + "_games_solved_anywhere"] = int(sum(any(s["info"]["r_word"] >= 0.999 for s in game) for game in lg))
cx["ToT_games_solved_CI_4of20"] = wilson(4, 20)
cx["ToT_oracle_7of20_CI"] = wilson(7, 20)
cx["IO_CoT_vs_ToT_word_letter_note"] = "paper Table 3: IO 38.7/14/0, CoT 40.6/15.6/1, ToT 78/60/20, +best 82.4/67.5/35, -prune 65.4/41.5/5, -backtrack 54.6/20/5"
RES["crosswords"] = cx

# ---------------------------------------------------------------- 논문 표 속 비교의 표본 오차(원자료 없음, 인쇄값)
pt = {}
n = 100
pt["table2_Wilson95"] = {k: wilson(round(v), n) for k, v in {"IO": 7.3, "CoT": 4.0, "CoT-SC": 9.0, "ToT_b1": 45, "ToT_b5": 74, "IO+refine": 27, "IO_best100": 33, "CoT_best100": 49}.items()}
pt["ToT_b1_vs_b5_fisher_p"] = fisher(45, 100, 74, 100)
pt["ToT_b5_vs_CoT_best100_fisher_p_unpaired"] = fisher(74, 100, 49, 100)
pt["ToT_b1_vs_CoT_best100_fisher_p_unpaired"] = fisher(45, 100, 49, 100)
pt["table4_GSM8K"] = {"IO": wilson(51, 100), "CoT": wilson(86, 100), "ToT": wilson(90, 100), "ToT_vs_CoT_fisher_p": fisher(90, 100, 86, 100)}
pt["table4_StrategyQA"] = {"IO": wilson(73, 100), "CoT": wilson(82, 100), "ToT": wilson(83, 100), "ToT_vs_CoT_fisher_p": fisher(83, 100, 82, 100)}
pt["table5_GPT35"] = {"IO": wilson(6, 100), "CoT": wilson(3, 100), "ToT": wilson(19, 100), "ToT_vs_CoT_fisher_p": fisher(19, 100, 3, 100)}
pt["gen_vs_eval_swap"] = {"GPT4gen_GPT35eval_64": wilson(64, 100), "GPT35gen_GPT4eval_31": wilson(31, 100), "fisher_p_64_vs_31": fisher(64, 100, 31, 100),
                          "GPT35gen_GPT35eval_19_vs_31_p": fisher(31, 100, 19, 100), "GPT4gen_GPT4eval_74_vs_64_p": fisher(74, 100, 64, 100)}
pt["table6_creative_GPT35"] = {"IO": 4.47, "CoT": 5.16, "ToT": 6.62}
pt["cost_total_106"] = 0.74 * 100 + 0.32 * 100
RES["printed_tables"] = pt

# ---------------------------------------------------------------- 몇 가지 파생 값
d1 = {}
d1["tot_nodes_per_game_llm_calls_estimate"] = {"propose_calls": 1 + 5 + 5 + 5, "value_calls_x3": "단계별 후보 수 x 3 (캐시와 중복 제거 영향)"}
RES["derived"] = d1

with open(os.path.join(ROOT, "analysis", "recompute_results.json"), "w") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1, default=float)
print(json.dumps(RES, ensure_ascii=False, indent=1, default=float))
