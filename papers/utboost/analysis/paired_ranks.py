"""UTBoost 부록 표의 원래(수정 전) 리더보드를, SWE-bench/experiments 의 에이전트별 해결 목록으로 짝지어 다시 본다.

입력
  analysis/leaderboard_tables.json     recompute.py 가 논문 부록 표 1, 2 에서 파싱한 표
  analysis/recompute_results.json      recompute.py 결과(에이전트별 원래 해결 수, 수정 후 해결 수)
  data/exp/{lite,verified}/<폴더>.json SWE-bench/experiments evaluation/<split>/<폴더>/results/results.json (resolved 목록)
  repo/ (공식 저장소: augTest.json, my_class_list_*.pkl 의 문자열)
출력  analysis/paired_results.json, analysis/experiments_map.json

하는 일
  1. 표의 에이전트 행을 experiments 폴더에 짝짓기(해결 수 일치 + 이름 겹침), 해결 수가 표와 같은지 확인
  2. 이웃 순위 쌍의 짝지은 McNemar 정확 검정(원래 리더보드), Holm
  3. 인스턴스 부트스트랩(실제 해결 행렬을 복원추출, 시드 고정)으로 순위 구간과 이웃 순위 우열 확률
  4. 논문이 센 '순위 뒤바뀜' 쌍이 원래 짝지은 자료에서 구분 가능했는가
  5. 보강 테스트가 있는 인스턴스(공식 저장소 augTest.json)에서 해결된 패치 수의 합이 논문의 599, 584 와 맞는가
모델 호출, 하네스·도커 실행, 생성 테스트 실행은 하지 않는다.
"""
import json, math, os, re, itertools
from math import comb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
N = {"lite": 300, "verified": 500}
tabs = json.load(open("analysis/leaderboard_tables.json"))
rec = json.load(open("analysis/recompute_results.json"))["leaderboard"]


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = [comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in pk if p <= pk[k] + 1e-15))


def toks(s):
    s = re.sub(r"\([^()]*,\s*\d{4}[a-z]?\)\s*$", "", s)  # 인용 괄호 제거
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ("v", "agent", "tools")] or ["x"]


def score(name, folder):
    flat = re.sub(r"[^a-z0-9]", "", folder.lower())
    return sum(1 for w in toks(name) if w in flat)


ids = {}
for n in ("lite", "verified"):
    b = open(f"repo/assets/useful_scripts/my_class_list_{n}.pkl", "rb").read()
    ids[n] = sorted({i.decode() for i in re.findall(rb"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-\d+", b)})
aug = json.load(open("repo/assets/useful_scripts/augTest.json"))

OUT, MAP = {}, {}
for sp in ("lite", "verified"):
    n = N[sp]
    idx = {i: j for j, i in enumerate(ids[sp])}
    ex = {}
    for f in sorted(os.listdir(f"data/exp/{sp}")):
        d = json.load(open(f"data/exp/{sp}/{f}"))
        ex[f[:-5]] = sorted(set(d["resolved"]))
    pairs = sorted(rec[sp]["pairs"], key=lambda p: p["o_rank"])
    # 1. 짝짓기: 해결 수가 같은 후보 중 이름 겹침이 큰 것, 폴더 중복 없이
    used, assign, missing = set(), {}, []
    order = sorted(pairs, key=lambda p: sum(1 for v in ex.values() if len(v) == p["o_k"]))  # 후보가 적은 행부터
    for p in order:
        cand = [f for f, v in ex.items() if len(v) == p["o_k"] and f not in used]
        if not cand:  # 현재 experiments 저장소의 해결 수가 표와 다른 행(재평가 등)은 짝지은 분석에서 뺀다
            missing.append((p["o_rank"], p["name"], p["o_k"]))
            continue
        best = max(cand, key=lambda f: score(p["name"], f))
        used.add(best)
        assign[p["o_rank"]] = best
    pairs = [p for p in pairs if p["o_rank"] in assign]
    OUT.setdefault("_missing", {})[sp] = missing
    MAP[sp] = {str(p["o_rank"]): dict(name=p["name"], folder=assign[p["o_rank"]], o_k=p["o_k"]) for p in pairs}
    # 해결 행렬
    M = np.zeros((len(pairs), n), dtype=np.int8)
    for r, p in enumerate(pairs):
        res = ex[assign[p["o_rank"]]]
        for i in res:
            M[r, idx[i]] = 1  # 목록 밖 id 면 KeyError -> 분할 불일치
        assert M[r].sum() == p["o_k"], (sp, p["name"])
    R = {}
    R["n_agents"] = len(pairs)
    R["rows_without_exact_experiment_match"] = missing
    R["all_ids_in_split"] = True
    # 이웃 순위 쌍(원래 목록 순서, 해결 수 내림차순)의 짝지은 McNemar
    adj = []
    for r in range(len(pairs) - 1):
        a, b = M[r], M[r + 1]
        ba = int(((a == 1) & (b == 0)).sum())
        ca = int(((a == 0) & (b == 1)).sum())
        p = binom_two_sided(min(ba, ca), ba + ca)
        adj.append(dict(rank_a=pairs[r]["o_rank"], rank_b=pairs[r + 1]["o_rank"], net=pairs[r]["o_k"] - pairs[r + 1]["o_k"], b=ba, c=ca, p=p))
    # Holm
    srt = sorted(range(len(adj)), key=lambda i: adj[i]["p"])
    m = len(adj)
    run = 0.0
    for rank_i, i in enumerate(srt):
        run = max(run, min(1.0, (m - rank_i) * adj[i]["p"]))
        adj[i]["p_holm"] = run
    R["adjacent_pairs"] = m
    R["adjacent_p_lt_0.05_raw"] = sum(a["p"] < 0.05 for a in adj)
    R["adjacent_p_lt_0.05_holm"] = sum(a["p_holm"] < 0.05 for a in adj)
    R["adjacent_discordant_median"] = sorted(a["b"] + a["c"] for a in adj)[len(adj) // 2]
    R["adjacent_discordant_min_max"] = [min(a["b"] + a["c"] for a in adj), max(a["b"] + a["c"] for a in adj)]
    R["adjacent_net_zero_pairs"] = sum(a["net"] == 0 for a in adj)
    R["adjacent_detail"] = adj
    # 모든 쌍 중 짝지은 McNemar p<0.05 인 비율(원래 목록)
    cnt = tot = 0
    for r1 in range(len(pairs)):
        for r2 in range(r1 + 1, len(pairs)):
            a, b = M[r1], M[r2]
            ba = int(((a == 1) & (b == 0)).sum()); ca = int(((a == 0) & (b == 1)).sum())
            tot += 1
            cnt += binom_two_sided(min(ba, ca), ba + ca) < 0.05
    R["all_pairs_p_lt_0.05"] = [cnt, tot, round(100 * cnt / tot, 1)]
    # 3. 인스턴스 부트스트랩
    rng = np.random.default_rng(20241215)
    B = 2000
    ranks = np.zeros((B, len(pairs)), dtype=np.int16)
    tie_or_win = np.zeros(len(pairs) - 1)
    win = np.zeros(len(pairs) - 1)
    for t in range(B):
        sel = rng.integers(0, n, n)
        cnts = M[:, sel].sum(1)
        ranks[t] = 1 + (cnts[None, :] > cnts[:, None]).sum(1)
        win += cnts[:-1] > cnts[1:]
        tie_or_win += cnts[:-1] >= cnts[1:]
    lo = np.percentile(ranks, 2.5, axis=0); hi = np.percentile(ranks, 97.5, axis=0)
    R["bootstrap_B"] = B
    R["rank_ci_width_median"] = float(np.median(hi - lo))
    R["rank_ci"] = [dict(o_rank=pairs[i]["o_rank"], name=pairs[i]["name"][:40], lo=float(lo[i]), hi=float(hi[i])) for i in range(len(pairs))]
    R["top1_rank_ci"] = [float(lo[0]), float(hi[0])]
    R["top3_rank_ci"] = [[float(lo[i]), float(hi[i])] for i in range(3)]
    R["adjacent_P_a_beats_b"] = [round(float(x), 3) for x in win / B]
    R["adjacent_P_a_beats_b_ge_0.95"] = int(sum(win / B >= 0.95))
    R["adjacent_P_a_beats_b_ge_0.80"] = int(sum(win / B >= 0.80))
    R["adjacent_P_a_beats_b_median"] = round(float(np.median(win / B)), 3)
    # 4. 논문이 센 뒤바뀜(엄밀한 순서 반전) 쌍의 원래 짝지은 검정
    sw = []
    for r1, r2 in itertools.combinations(range(len(pairs)), 2):
        p1, p2 = pairs[r1], pairs[r2]
        if (p1["o_k"] - p2["o_k"]) * (p1["u_k"] - p2["u_k"]) < 0:
            a, b = M[r1], M[r2]
            ba = int(((a == 1) & (b == 0)).sum()); ca = int(((a == 0) & (b == 1)).sum())
            sw.append(dict(a=p1["name"][:30], b=p2["name"][:30], o_net=p1["o_k"] - p2["o_k"], b_=ba, c_=ca, p=binom_two_sided(min(ba, ca), ba + ca)))
    R["swaps"] = sw
    R["swaps_n"] = len(sw)
    R["swaps_min_p"] = min((s["p"] for s in sw), default=None)
    R["swaps_p_lt_0.05"] = sum(s["p"] < 0.05 for s in sw)
    # 5. 보강 테스트 인스턴스에서 해결된 패치 수
    F = [i for i in aug if i in idx]
    Fi = [idx[i] for i in F]
    R["aug_instances_in_split"] = len(F)
    per_agent = M[:, Fi].sum(1)
    R["patches_on_aug_instances"] = int(per_agent.sum())
    R["paper_patches_on_flagged"] = {"lite": 599, "verified": 584}[sp]
    R["patch_share_on_aug_instances_pct"] = round(100 * per_agent.sum() / M.sum(), 1)
    drops = np.array([p["drop"] for p in pairs])
    R["drop_sum"] = int(drops.sum())
    R["drop_le_aug_patches_all_agents"] = bool((drops <= per_agent).all())
    R["agents_drop_exceeds_aug_patches"] = [pairs[i]["name"][:30] for i in range(len(pairs)) if drops[i] > per_agent[i]]
    # 수정 후 점수 낮춘 에이전트 중 보강 인스턴스에 해결이 하나도 없던 에이전트
    R["agents_with_drop_but_no_patch_on_aug"] = int(((drops > 0) & (per_agent == 0)).sum())
    R["cov_orig_solved_instances_any"] = int((M.sum(0) > 0).sum())
    R["paper_resolved_by_any"] = {"lite": 224, "verified": 408}[sp]
    # 순위 상관: 원래 목록의 해결 수와 보강 인스턴스 해결 수
    R["corr_origk_vs_aug_patches"] = round(float(np.corrcoef([p["o_k"] for p in pairs], per_agent)[0, 1]), 3)
    OUT[sp] = R

json.dump(OUT, open("analysis/paired_results.json", "w"), ensure_ascii=False, indent=1)
json.dump(MAP, open("analysis/experiments_map.json", "w"), ensure_ascii=False, indent=1)
for sp in ("lite", "verified"):
    r = OUT[sp]
    print(sp, {k: r[k] for k in r if k not in ("adjacent_detail", "rank_ci", "adjacent_P_a_beats_b", "swaps")})
    print("swaps", r["swaps"])
