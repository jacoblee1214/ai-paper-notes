"""FAMAS 공개 저장소(geyu00/FAMAS, 커밋 9e4fd18)의 llm_cluster 궤적으로 스펙트럼 단계를 다시 계산하고
단순 기준선·검정을 더한다. 모델 호출 없음, 공식 코드 실행 없음.
사용: (spectrum_fa/ 에서) python3 -I analysis/recompute_famas.py
"""
import json, os, sys, math, random
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from famas_core import *
R = os.path.join(HERE, "..", "repo") + "/"
WW = os.path.join(HERE, "..", "..", "who_and_when", "repo", "Who&When") + "/"
rng = np.random.default_rng(0)

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))

def mcnemar_exact(a, b):
    a = np.asarray(a, int); b = np.asarray(b, int)
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(n10, n01), n, 0.5))
    return n10, n01, p

def boot_diff(a, b, B=10000):
    a = np.asarray(a, float); b = np.asarray(b, float); d = a - b; n = len(d)
    idx = rng.integers(0, n, size=(B, n)); m = d[idx].mean(1)
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)

def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj.tolist()

# ---------------------------------------------------------------- 로드
tasks = []   # dict per task
for bench, gl in GROUPS.items():
    gt = {}
    for l in open(R + f"data/expected_results/{bench}.txt", encoding="utf-8"):
        if "$$$" in l:
            k, v = l.rstrip("\n").split("$$$", 1); gt[k] = json.loads(v)
    for g in gl:
        for t in sorted(os.listdir(R + f"data/trajectories/{g}")):
            d = R + f"data/trajectories/{g}/{t}"
            ok, trs = load_task(d, g)
            uni, idx, M = build_matrix(trs)
            raw = [json.loads(l) for l in open(d + "/llm_cluster/20.jsonl", encoding="utf-8")]
            tasks.append(dict(bench=bench, group=g, id=t, ok=ok, trs=trs, uni=uni, idx=idx, M=M, gt=gt[t], raw20=raw))
print("tasks", len(tasks))
B = {b: [x for x in tasks if x["bench"] == b] for b in GROUPS}
out = {"n_tasks": {b: len(v) for b, v in B.items()}}

# ---------------------------------------------------------------- A. 데이터 요약
def ns(x): return int(sum(x["ok"][:20]))
summ = {}
for b, v in B.items():
    nsl = [ns(x) for x in v]
    cand = [len(set(x["trs"][20])) for x in v]
    gin = [tuple(x["gt"][k] for k in ("agent", "action", "state")) in set(x["trs"][20]) for x in v]
    mult = [sum(1 for t in x["trs"][20] if t == tuple(x["gt"][k] for k in ("agent", "action", "state"))) for x in v]
    summ[b] = dict(n=len(v), orig_failed=int(sum(not x["ok"][20] for x in v)), tasks_zero_success_replays=int(sum(s == 0 for s in nsl)),
                   mean_success_replays=float(np.mean(nsl)), total_success_replays=int(sum(nsl)), total_replays=20 * len(v),
                   tasks_ge1_success=int(sum(s > 0 for s in nsl)), cand_median=float(np.median(cand)), cand_mean=float(np.mean(cand)),
                   gt_in_candidates=int(sum(gin)), gt_multiplicity_gt1_among_present=int(sum(m > 1 for m in mult)),
                   traj_len_median=float(np.median([len(x["trs"][20]) for x in v])))
out["data_summary"] = summ
tot0 = sum(summ[b]["tasks_zero_success_replays"] for b in summ); out["tasks_zero_success_total"] = tot0
if os.path.isdir(WW):
    # 누락 과제
    ids_alg = {x["id"] for x in B["algorithm_generated"]}
    ww_alg = sorted(os.path.splitext(f)[0] for f in os.listdir(WW + "Algorithm-Generated"))
    miss = sorted(set(ww_alg) - ids_alg, key=int); out["alg_missing_from_release"] = miss
    missinfo = []
    for m in miss:
        d = json.load(open(WW + f"Algorithm-Generated/{m}.json"))
        missinfo.append(dict(id=m, len=len(d["history"]), level=d.get("level"), mistake_step=d["mistake_step"], mistake_agent=d["mistake_agent"]))
    out["alg_missing_info"] = missinfo
    # 라벨 일치
    cons = {}
    ag_map = {"MagenticOneOrchestrator": "Orchestrator"}
    hh = {json.load(open(WW + "Hand-Crafted/" + f))["question_ID"]: json.load(open(WW + "Hand-Crafted/" + f)) for f in os.listdir(WW + "Hand-Crafted")}
    agree = 0; n = 0; stepmatch = 0; stepn = 0
    for x in B["hand_crafted"]:
        w = hh.get(x["id"])
        if not w: continue
        n += 1; a = ag_map.get(x["gt"]["agent"], x["gt"]["agent"])
        agree += int(a == w["mistake_agent"])
        ms = int(w["mistake_step"]); rows = [r for r in x["raw20"] if r.get("index") == ms]
        gtt = tuple(x["gt"][k] for k in ("agent", "action", "state"))
        stepn += 1; stepmatch += int(any((r["agent"], r["action"], r["state"]) == gtt for r in rows))
    cons["hand"] = dict(n=n, agent_agree=agree, gt_triple_at_mistake_step_index=stepmatch)
    agree = 0; n = 0; stepmatch = 0
    for x in B["algorithm_generated"]:
        p = WW + f"Algorithm-Generated/{x['id']}.json"
        if not os.path.exists(p): continue
        w = json.load(open(p)); n += 1
        agree += int(x["gt"]["agent"] == w["mistake_agent"])
        ms = int(w["mistake_step"]); rows = [r for r in x["raw20"] if r.get("index") == ms]
        gtt = tuple(x["gt"][k] for k in ("agent", "action", "state"))
        stepmatch += int(any((r["agent"], r["action"], r["state"]) == gtt for r in rows))
    cons["alg"] = dict(n=n, agent_agree=agree, gt_triple_at_mistake_step_index=stepmatch)
    out["label_consistency_vs_whowhen"] = cons

else:
    out["label_check_skipped"] = "Who&When 저장소가 없어 누락 과제와 라벨 일치 점검을 건너뜀"

# ---------------------------------------------------------------- B. Famas 변형
def run(task, **kw):
    s = score_failed(task["M"], task["uni"], task["ok"], 20, **kw)
    cand, rk = attribute(task["trs"][20], task["uni"], task["idx"], s)
    g = task["gt"]; return hits(cand, rk, (g["agent"], g["action"], g["state"]), g["agent"])
def sweep(**kw):
    H = {b: [run(x, **kw) for x in v] for b, v in B.items()}
    return H
VARIANTS = {
    "Famas": dict(formula="kulczynski2"),
    "Famas-Ochiai": dict(formula="ochiai", use_lambda=False, use_beta=False, use_gamma=False),
    "Famas-Tarantula": dict(formula="tarantula", use_lambda=False, use_beta=False, use_gamma=False),
    "Famas-Jaccard": dict(formula="jaccard", use_lambda=False, use_beta=False, use_gamma=False),
    "Famas-Dstar2": dict(formula="dstar2", use_lambda=False, use_beta=False, use_gamma=False),
    "Famas-Kulczynski2": dict(formula="kulczynski2", use_lambda=False, use_beta=False, use_gamma=False),
    "Famas-Obeta(gamma off)": dict(formula="kulczynski2", use_gamma=False),
    "Famas-Ogamma(beta off)": dict(formula="kulczynski2", use_beta=False),
    "Famas-Olambda(lambda off)": dict(formula="kulczynski2", use_lambda=False),
}
VH = {}
tab = {}
for nme, kw in VARIANTS.items():
    H = sweep(**kw); VH[nme] = H
    row = {}
    for b in B:
        n = len(B[b])
        row[b] = {k: int(sum(h[k] for h in H[b])) for k in ("lag", "len", "sg", "sa")}
        row[b]["n"] = n
    row["total"] = {k: row["hand_crafted"][k] + row["algorithm_generated"][k] for k in ("lag", "len", "sg", "sa")}
    tab[nme] = row
out["variants"] = tab
out["paper_table2_counts"] = {"Famas": [106, 54], "Famas-Ochiai": [100, 40], "Famas-Tarantula": [5, 4], "Famas-Jaccard": [98, 38], "Famas-Dstar2": [98, 38], "Famas-Kulczynski2": [100, 39],
                              "Famas-Obeta(gamma off)": [106, 51], "Famas-Ogamma(beta off)": [103, 51], "Famas-Olambda(lambda off)": [104, 43]}
# 평균 순위가 int 처리로 동률을 1위로 만드는 정도
tie = {}
for b in B:
    H = VH["Famas"][b]
    tie[b] = dict(top_ties_ge2=int(sum(h["ntop"] >= 2 for h in H)), top_ties_eq2=int(sum(h["ntop"] == 2 for h in H)),
                  top_ties_ge3=int(sum(h["ntop"] >= 3 for h in H)), lenient_minus_strict_action=int(sum(h["len"] for h in H) - sum(h["sa"] for h in H)),
                  lenient_minus_strict_agent=int(sum(h["lag"] for h in H) - sum(h["sg"] for h in H)))
out["ties_famas"] = tie

# λ 스윕
lam = {}
for L in [0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]:
    H = sweep(formula="kulczynski2", lam=L)
    lam[str(L)] = {"agent": int(sum(h["lag"] for b in H for h in H[b])), "action": int(sum(h["len"] for b in H for h in H[b]))}
out["lambda_sweep"] = lam

# ---------------------------------------------------------------- C. 단순 기준선 (같은 튜플 수준)
def cand_info(x):
    tr = x["trs"][20]; cand = sorted(set(tr), key=lambda t: (t[0], t[1], t[2]))
    g = x["gt"]; gtt = (g["agent"], g["action"], g["state"])
    cnt = {c: tr.count(c) for c in cand}
    cover = {c: int(sum(1 for t in x["trs"] if c in t)) for c in cand}
    return cand, gtt, cnt, cover, tr
def tie_hit(vals, cand, gtt):
    if gtt not in cand: return 0.0
    mx = max(vals.values()); top = [c for c in cand if vals[c] == mx]
    return (1.0 / len(top)) if gtt in top else 0.0
def agent_tie(valsA, ga):
    mx = max(valsA.values()); top = [a for a in valsA if valsA[a] == mx]
    return (1.0 / len(top)) if ga in top else 0.0
BASE = {}
for b, v in B.items():
    rows = {k: [] for k in ["act_rand_uniform", "act_most_freq_in_orig", "act_coverage_only", "act_first", "act_last",
                            "ag_rand_triple", "ag_rand_agent", "ag_first_speaker", "ag_last_speaker", "ag_most_freq_speaker", "ag_coverage_top"]}
    for x in v:
        cand, gtt, cnt, cover, tr = cand_info(x); ga = gtt[0]
        rows["act_rand_uniform"].append(1.0 / len(cand) if gtt in cand else 0.0)
        rows["act_most_freq_in_orig"].append(tie_hit(cnt, cand, gtt))
        rows["act_coverage_only"].append(tie_hit(cover, cand, gtt))
        rows["act_first"].append(float(len(tr) > 0 and tr[0] == gtt))
        rows["act_last"].append(float(len(tr) > 0 and tr[-1] == gtt))
        rows["ag_rand_triple"].append(sum(1 for c in cand if c[0] == ga) / len(cand))
        ags = sorted({c[0] for c in cand}); rows["ag_rand_agent"].append(1.0 / len(ags) if ga in ags else 0.0)
        rows["ag_first_speaker"].append(float(tr[0][0] == ga)); rows["ag_last_speaker"].append(float(tr[-1][0] == ga))
        cnta = {}
        for t in tr: cnta[t[0]] = cnta.get(t[0], 0) + 1
        rows["ag_most_freq_speaker"].append(agent_tie(cnta, ga))
        # 커버리지 최상위 튜플들의 에이전트가 정답 에이전트인 확률(동률 균등)
        mx = max(cover.values()); top = [c for c in cand if cover[c] == mx]
        rows["ag_coverage_top"].append(sum(1 for c in top if c[0] == ga) / len(top))
    BASE[b] = rows
# 상수 기준선 (표본 내 최빈 정답 에이전트)
const = {}
for b, v in B.items():
    from collections import Counter
    c = Counter(x["gt"]["agent"] for x in v); a, k = c.most_common(1)[0]
    const[b] = dict(agent=a, k=k, n=len(v), top5=c.most_common(5))
out["const_agent"] = const
# 표 집계
basetab = {}
for b in B:
    n = len(B[b]); basetab[b] = {k: float(np.sum(v)) for k, v in BASE[b].items()}; basetab[b]["n"] = n
out["baselines_expected_hits"] = basetab

# ---------------------------------------------------------------- D. 검정
def vec(nme, b, key): return [h[key] for h in VH[nme][b]]
T = []   # 비교 목록
for b in list(B) + ["all"]:
    bs = list(B) if b == "all" else [b]
    def cat(f): return sum([f(bb) for bb in bs], [])
    famA = cat(lambda bb: vec("Famas", bb, "len")); famG = cat(lambda bb: vec("Famas", bb, "lag"))
    n = len(famA)
    cmpA = {"Ochiai(plain)": cat(lambda bb: vec("Famas-Ochiai", bb, "len")), "Kulczynski2(plain)": cat(lambda bb: vec("Famas-Kulczynski2", bb, "len")),
            "rand_uniform": cat(lambda bb: BASE[bb]["act_rand_uniform"]), "most_freq_in_orig": cat(lambda bb: BASE[bb]["act_most_freq_in_orig"]),
            "coverage_only": cat(lambda bb: BASE[bb]["act_coverage_only"]), "first": cat(lambda bb: BASE[bb]["act_first"]), "last": cat(lambda bb: BASE[bb]["act_last"])}
    cmpG = {"Ochiai(plain)": cat(lambda bb: vec("Famas-Ochiai", bb, "lag")), "Kulczynski2(plain)": cat(lambda bb: vec("Famas-Kulczynski2", bb, "lag")),
            "rand_agent": cat(lambda bb: BASE[bb]["ag_rand_agent"]), "rand_triple": cat(lambda bb: BASE[bb]["ag_rand_triple"]),
            "first_speaker": cat(lambda bb: BASE[bb]["ag_first_speaker"]), "last_speaker": cat(lambda bb: BASE[bb]["ag_last_speaker"]),
            "most_freq_speaker": cat(lambda bb: BASE[bb]["ag_most_freq_speaker"]), "coverage_top_agent": cat(lambda bb: BASE[bb]["ag_coverage_top"])}
    for lvl, fam, cm in (("action", famA, cmpA), ("agent", famG, cmpG)):
        fam_k = int(sum(fam)); lo, hi = wilson(fam_k, n)
        for nm, bv in cm.items():
            d, dl, dh = boot_diff(fam, bv)
            r = dict(bench=b, level=lvl, vs=nm, n=n, famas=fam_k, famas_pct=100 * fam_k / n, wilson=[lo, hi], base_hits=float(np.sum(bv)), base_pct=100 * float(np.mean(bv)), diff_pp=d, diff_ci=[dl, dh])
            if all(float(x) in (0.0, 1.0) for x in bv):
                n10, n01, p = mcnemar_exact(fam, bv); r.update(n10=n10, n01=n01, p=p, test="McNemar exact")
            else:
                # 분수 적중(동률·무작위)은 짝 부트스트랩 구간으로만 판단하고, p는 부호 반전 순열 검정으로 낸다
                dd = np.asarray(fam, float) - np.asarray(bv, float)
                obs = abs(dd.mean()); sg = rng.choice([-1, 1], size=(20000, len(dd)))
                r.update(p=float(((np.abs((sg * dd).mean(1)) >= obs - 1e-12).mean())), test="sign-flip permutation")
            T.append(r)
# Holm: bench x level 별 가족
for b in list(B) + ["all"]:
    for lvl in ("action", "agent"):
        sub = [r for r in T if r["bench"] == b and r["level"] == lvl]
        adj = holm([r["p"] for r in sub])
        for r, a in zip(sub, adj): r["p_holm"] = a
out["tests"] = T

# ---------------------------------------------------------------- E. 재실행 수 k 부분표집 (공식 subsample.py와 같은 아이디어: 원본 유지, 재실행 k개 무작위)
def sub_task(x, ks):
    keep = sorted(ks) + [20]
    trs = [x["trs"][i] for i in keep]; ok = [x["ok"][i] for i in keep]
    uni, idx, M = build_matrix(trs)
    s = score_failed(M, uni, ok, len(keep) - 1)
    cand, rk = attribute(trs[-1], uni, idx, s); g = x["gt"]
    return hits(cand, rk, (g["agent"], g["action"], g["state"]), g["agent"])
sub = {}
for k in (5, 10, 15):
    ag = []; ac = []
    for rep in range(100):
        a = c = 0
        for x in tasks:
            ks = rng.choice(20, size=k, replace=False); h = sub_task(x, ks); a += h["lag"]; c += h["len"]
        ag.append(a); ac.append(c)
    sub[str(k)] = dict(reps=100, agent_mean=float(np.mean(ag)), agent_sd=float(np.std(ag, ddof=1)), agent_min=min(ag), agent_max=max(ag),
                       action_mean=float(np.mean(ac)), action_sd=float(np.std(ac, ddof=1)), action_min=min(ac), action_max=max(ac))
out["subsample"] = sub

# ---------------------------------------------------------------- F. 재실행 성공 유무로 층화
strat = {}
for b, v in B.items():
    for nm, f in (("zero_success", lambda x: ns(x) == 0), ("some_success", lambda x: ns(x) > 0)):
        sel = [i for i, x in enumerate(v) if f(x)]
        H = VH["Famas"][b]
        strat[f"{b}:{nm}"] = dict(n=len(sel), agent=int(sum(H[i]["lag"] for i in sel)), action=int(sum(H[i]["len"] for i in sel)),
                                  cov_only_action=float(sum(BASE[b]["act_coverage_only"][i] for i in sel)),
                                  cov_only_agent=float(sum(BASE[b]["ag_coverage_top"][i] for i in sel)))
out["stratified_by_replay_success"] = strat
# Famas 와 coverage-only 가 같은 1위를 내는 과제 수
same = {}
for b, v in B.items():
    same[b] = dict(n=len(v))
out["_note"] = "tie_hit 기준선은 동률을 균등 분할한 기대 적중이다."
json.dump(out, open(os.path.join(HERE, "recompute_famas_results.json"), "w"), indent=1, ensure_ascii=False)
print("done")
