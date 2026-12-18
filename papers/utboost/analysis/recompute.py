"""UTBoost (arXiv:2506.09289, ACL 2025) 표 재계산과 작은 통계 검정.

입력
  paper/paper.txt                       Anthology PDF의 pdftotext -layout 결과 (부록 표 1, 2)
  repo/                                 공식 저장소(CUHK-Shenzhen-SE/UTBoost, 커밋 4f32782), 정적으로만 읽음
  data/gen/dir_generated_test_cases/    repo/assets/useful_scripts/dir_generated_test_cases.zip 을 푼 것
출력
  analysis/recompute_results.json, analysis/leaderboard_tables.json

모델 호출, 하네스·도커 실행, 생성 테스트 실행은 하지 않는다. 피클 파일은 열지 않고 문자열만 정규식으로 읽는다.
"""
import json, math, re, os, sys, glob, itertools
from collections import Counter, defaultdict
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = {}


# ---------- 통계 도구 (표준 라이브러리만) ----------
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def binom_two_sided(k, n):
    """정확 이항 검정(p=0.5), 양측."""
    if n == 0:
        return 1.0
    pk = [comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in pk if p <= pk[k] + 1e-15))


def fisher_two_sided(a, b, c, d):
    """2x2 [[a,b],[c,d]] 정확 Fisher, 양측(확률 <= 관측)."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2

    def pr(x):
        return comb(r1, x) * comb(r2, c1 - x) / comb(n, c1)

    po = pr(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= po + 1e-12))


def kendall_tau(x, y):
    n = len(x)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += (x[i] > x[j]) - (x[i] < x[j]) if True else 0
    # 단순 tau-a 대신 tau-b
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    return (c - d) / math.sqrt((c + d + tx) * (c + d + ty))


# ---------- 1. 부록 표 1, 2 파싱 ----------
L = open("paper/paper.txt").read().split("\n")
i_t1 = next(i for i, l in enumerate(L) if "Original SWE-Bench Lite leaderboard" in l)
i_t2 = next(i for i, l in enumerate(L) if "Original SWE-Bench Verifiied leaderboard" in l)


def parse(a, b):
    out = []
    for ln in L[a:b]:
        t = re.split(r"\s{2,}", ln.strip())
        if len(t) == 5 and t[0].isdigit():
            out.append(dict(rank=int(t[0]), o_name=t[1], o_pct=float(t[2]), u_name=t[3], u_pct=float(t[4])))
    return out


def norm(name):
    name = re.sub(r"\s*\([^()]*,\s*\d{4}\)\s*$", "", name.strip())
    name = name.replace("Composio SWEkit", "Composio SWEkit")
    return name


tabs = {"lite": parse(i_t1, i_t2), "verified": parse(i_t2, len(L))}
N = {"lite": 300, "verified": 500}
assert len(tabs["lite"]) == 44 and len(tabs["verified"]) == 45
json.dump(tabs, open("analysis/leaderboard_tables.json", "w"), ensure_ascii=False, indent=1)

res_lb = {}
for sp, rows in tabs.items():
    n = N[sp]
    r = {}
    # 정수 격자 확인
    bad = []
    for x in rows:
        for key in ("o_pct", "u_pct"):
            k = round(x[key] * n / 100)
            if abs(k / n * 100 - x[key]) > 0.0051:
                bad.append((x["rank"], key, x[key]))
    r["non_integer_grid"] = bad
    # 에이전트 짝짓기: 정규화 이름, 중복 이름은 점수 순서로
    og, ug = defaultdict(list), defaultdict(list)
    for x in rows:
        og[norm(x["o_name"])].append(x)
        ug[norm(x["u_name"])].append(x)
    pairs, unmatched = [], []
    for nm, xs in og.items():
        ys = ug.get(nm, [])
        if len(xs) != len(ys):
            unmatched.append(nm)
            continue
        xs = sorted(xs, key=lambda x: -x["o_pct"])
        ys = sorted(ys, key=lambda y: -y["u_pct"])
        for x, y in zip(xs, ys):
            pairs.append(dict(name=nm, o_rank=x["rank"], o_pct=x["o_pct"], u_rank=y["rank"], u_pct=y["u_pct"]))
    r["unmatched_names"] = unmatched
    # 이름 표기 차이(예: 인용 소속 변경)는 같은 일련 위치의 퍼지 매칭으로 보완
    if unmatched:
        left_o = [x for x in rows if norm(x["o_name"]) in unmatched]
        left_u = [x for x in rows if norm(x["u_name"]) not in og]
        r["unmatched_detail"] = [x["o_name"] for x in left_o], [x["u_name"] for x in left_u]
    r["n_paired"] = len(pairs)
    for p in pairs:
        p["o_k"] = round(p["o_pct"] * n / 100)
        p["u_k"] = round(p["u_pct"] * n / 100)
        p["drop"] = p["o_k"] - p["u_k"]
    # 순위(표에 적힌 목록 위치)가 바뀐 에이전트 수
    r["position_changed"] = sum(p["o_rank"] != p["u_rank"] for p in pairs)
    r["paper_claim_changed"] = {"lite": 18, "verified": 11}[sp]
    # 동점을 같은 순위로 보는 경쟁 순위(1224)
    def comp_rank(vals):
        return [1 + sum(v2 > v for v2 in vals) for v in vals]
    ov = [p["o_pct"] for p in pairs]; uv = [p["u_pct"] for p in pairs]
    orc, urc = comp_rank(ov), comp_rank(uv)
    r["competition_rank_changed"] = sum(a != b for a, b in zip(orc, urc))
    r["n_tied_groups_orig"] = sum(1 for k, v in Counter(ov).items() if v > 1)
    r["n_tied_groups_upd"] = sum(1 for k, v in Counter(uv).items() if v > 1)
    # 점수 변화
    r["n_agents"] = len(pairs)
    r["agents_score_changed"] = sum(p["drop"] != 0 for p in pairs)
    r["agents_score_increased"] = sum(p["drop"] < 0 for p in pairs)
    drops = [p["drop"] for p in pairs]
    r["sum_drop_patches"] = sum(drops)
    r["paper_erroneous_patches"] = {"lite": 176, "verified": 169}[sp]
    r["drop_mean"] = round(sum(drops) / len(drops), 2)
    r["drop_max"] = max(drops)
    r["drop_median"] = sorted(drops)[len(drops) // 2]
    r["sum_orig_pass_patches"] = sum(p["o_k"] for p in pairs)
    r["pop_false_pass_rate_pct"] = round(100 * sum(drops) / sum(p["o_k"] for p in pairs), 2)
    r["pop_false_pass_wilson_pct"] = wilson(sum(drops), sum(p["o_k"] for p in pairs))
    # 순위 상관
    r["kendall_tau_b"] = round(kendall_tau(ov, uv), 4)
    # 엄밀한 뒤바뀜: 원래 a > b 인데 갱신 후 a < b (동점 제외)
    swaps = []
    for a, b in itertools.combinations(pairs, 2):
        if (a["o_k"] - b["o_k"]) * (a["u_k"] - b["u_k"]) < 0:
            hi, lo = (a, b) if a["o_k"] > b["o_k"] else (b, a)
            swaps.append(dict(hi=hi["name"], lo=lo["name"], orig_gap=hi["o_k"] - lo["o_k"], upd_gap=lo["u_k"] - hi["u_k"]))
    r["strict_swaps"] = len(swaps)
    r["strict_swap_orig_gap_hist"] = dict(sorted(Counter(s["orig_gap"] for s in swaps).items()))
    r["strict_swap_orig_gap_max"] = max([s["orig_gap"] for s in swaps], default=0)
    # 동점이 깨지거나 생긴 쌍
    ties_b = ties_m = 0
    for a, b in itertools.combinations(pairs, 2):
        if a["o_k"] == b["o_k"] and a["u_k"] != b["u_k"]:
            ties_b += 1
        if a["o_k"] != b["o_k"] and a["u_k"] == b["u_k"]:
            ties_m += 1
    r["pairs_tie_broken"], r["pairs_tie_made"] = ties_b, ties_m
    # 이웃 순위 구분 가능성: 최선의 쌍대 상황(불일치 쌍이 한 방향으로만, b=차이, c=0)에서도 McNemar 정확 검정 p
    def adj(key):
        s = sorted(pairs, key=lambda p: -p[key])
        res = []
        for a, b in zip(s, s[1:]):
            g = a[key] - b[key]
            res.append(g)
        return res

    for tag, key in (("orig", "o_k"), ("upd", "u_k")):
        gaps = adj(key)
        r[f"adjacent_gaps_{tag}"] = gaps
        r[f"adjacent_pairs_{tag}"] = len(gaps)
        r[f"adjacent_gap_le5_{tag}"] = sum(g <= 5 for g in gaps)
        r[f"adjacent_gap_ge6_{tag}"] = sum(g >= 6 for g in gaps)
        # 모든 쌍 중 최선의 경우에도 구분 불가(순이득 <= 5건)인 쌍의 비율
        ks = [p[key] for p in pairs]
        tot = len(ks) * (len(ks) - 1) // 2
        ind = sum(abs(a - b) <= 5 for a, b in itertools.combinations(ks, 2))
        r[f"all_pairs_gap_le5_{tag}"] = [ind, tot, round(100 * ind / tot, 1)]
    r["best_case_mcnemar_p_by_gap"] = {g: round(min(1.0, 2 * 0.5 ** g), 4) for g in range(0, 9)}
    r["gap_needed_for_p_lt_0.05"] = next(g for g in range(1, 30) if 2 * 0.5 ** g < 0.05)
    # 비짝 이항 Wilson: 이웃 쌍의 구간이 겹치는 비율 (비짝이므로 보수적이지 않은 쪽이 아니라, 짝 정보가 없을 때의 상한 잡음)
    def wilson_frac(k):
        lo, hi = wilson(k, n)
        return lo, hi
    for tag, key in (("orig", "o_k"), ("upd", "u_k")):
        s = sorted(pairs, key=lambda p: -p[key])
        ov_cnt = sum(wilson_frac(a[key])[0] <= wilson_frac(b[key])[1] for a, b in zip(s, s[1:]))
        r[f"adjacent_wilson_overlap_{tag}"] = [ov_cnt, len(s) - 1]
        top = s[0]
        r[f"top_wilson_{tag}"] = dict(name=top["name"], pct=top[key] / n * 100, ci=wilson(top[key], n))
    r["pairs"] = pairs
    r["swaps"] = swaps
    res_lb[sp] = r

# Amazon Q vs devlo (Verified 1·2위)
vq = next(p for p in res_lb["verified"]["pairs"] if p["name"].startswith("Amazon Q Developer Agent (v20241202"))
vd = next(p for p in res_lb["verified"]["pairs"] if p["name"].startswith("devlo"))
res_lb["verified"]["amazonq_vs_devlo"] = dict(
    orig_k=(vq["o_k"], vd["o_k"]), upd_k=(vq["u_k"], vd["u_k"]), drops=(vq["drop"], vd["drop"]),
    orig_gap=vq["o_k"] - vd["o_k"],
    best_case_mcnemar_p_orig=round(min(1.0, 2 * 0.5 ** (vq["o_k"] - vd["o_k"])), 4),
    drop_diff_exact_binom_p=round(binom_two_sided(3, 10), 4),  # 7 대 3 (동일 확률 가정, 서술용)
)
OUT["leaderboard"] = res_lb

# ---------- 2. 본문 수치 산술 ----------
text = {}
text["rates"] = {
    "23/300 insufficient Lite": [round(100 * 23 / 300, 2), wilson(23, 300)],
    "26/500 insufficient Verified": [round(100 * 26 / 500, 2), wilson(26, 500)],
    "164/300 annotation Lite": [round(100 * 164 / 300, 2), wilson(164, 300)],
    "271/500 annotation Verified": [round(100 * 271 / 500, 2), wilson(271, 500)],
    "170/599 erroneous in flagged Lite": [round(100 * 170 / 599, 2), wilson(170, 599)],
    "92/584 erroneous in flagged Verified": [round(100 * 92 / 584, 2), wilson(92, 584)],
    "143/170 django+sympy Lite": [round(100 * 143 / 170, 2)],
    "76/92 django+sympy Verified": [round(100 * 76 / 92, 2)],
    "224/300 resolved by any Lite": [round(100 * 224 / 300, 2)],
    "18/44 rank Lite": [round(100 * 18 / 44, 2)],
    "11/45 rank Verified": [round(100 * 11 / 45, 2)],
}
text["paper_text_says"] = {"164/300": "54.6% (intro/conclusion '54.6%'), 54.7% (RQ2)", "92/584": "15.7% (본문)", "224/300": "74.6% (한계 절)"}
text["union_checks"] = {
    "Lite: 170 (tests) + 64 (parser) - union 176": 170 + 64 - 176,
    "Verified: 92 (tests) + 79 (parser) - union 169": 92 + 79 - 169,
    "instances: 23 + 26 - 36": 23 + 26 - 36,
}
resolved_v = round(0.816 * 500)
text["flag_rate_among_resolved"] = {
    "Lite 23/224": [round(100 * 23 / 224, 1), wilson(23, 224)],
    "Verified 26/408": [round(100 * 26 / resolved_v, 1), wilson(26, resolved_v)],
    "fisher_lite_vs_verified_instances(23/224 vs 26/408)": round(fisher_two_sided(23, 224 - 23, 26, resolved_v - 26), 4),
    "fisher_lite_vs_verified_instances(23/300 vs 26/500)": round(fisher_two_sided(23, 277, 26, 474), 4),
}
OUT["text_arithmetic"] = text

# ---------- 3. 저장소 파일 대조 (정적) ----------
rp = {}
ids = {}
for n in ("lite", "verified"):
    b = open(f"repo/assets/useful_scripts/my_class_list_{n}.pkl", "rb").read()
    s = sorted(set(i.decode() for i in re.findall(rb"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-\d+", b)))
    ids[n] = [i for i in s if re.fullmatch(r"[\w.-]+__[\w.-]+-\d+", i)]
rp["n_ids"] = {k: len(v) for k, v in ids.items()}
repo_of = lambda i: i.split("__")[0] + "/" + i.split("__")[1].rsplit("-", 1)[0]
rp["repo_mix"] = {n: dict(Counter(repo_of(i) for i in v)) for n, v in ids.items()}

aug = json.load(open("repo/assets/useful_scripts/augTest.json"))
rp["aug_n"] = len(aug)
aug_lite = [i for i in aug if i in set(ids["lite"])]
aug_ver = [i for i in aug if i in set(ids["verified"])]
rp["aug_in_lite"] = len(aug_lite)
rp["aug_in_verified"] = len(aug_ver)
rp["aug_in_both"] = len(set(aug_lite) & set(aug_ver))
rp["aug_in_neither"] = [i for i in aug if i not in set(ids["lite"]) | set(ids["verified"])]
rp["aug_repo_counts"] = {"all": dict(Counter(repo_of(i) for i in aug)),
                         "lite": dict(Counter(repo_of(i) for i in aug_lite)),
                         "verified": dict(Counter(repo_of(i) for i in aug_ver))}
for tag, lst, ref in (("lite", aug_lite, ids["lite"]), ("verified", aug_ver, ids["verified"])):
    ds = sum(repo_of(i) in ("django/django", "sympy/sympy") for i in lst)
    dr = sum(repo_of(i) in ("django/django", "sympy/sympy") for i in ref)
    rp[f"django_sympy_share_aug_{tag}"] = [ds, len(lst), round(100 * ds / len(lst), 1)]
    rp[f"django_sympy_share_benchmark_{tag}"] = [dr, len(ref), round(100 * dr / len(ref), 1)]
    rp[f"fisher_django_sympy_aug_vs_rest_{tag}"] = round(fisher_two_sided(ds, len(lst) - ds, dr - ds, (len(ref) - len(lst)) - (dr - ds)), 4)

# 파서로 바뀐 주석
for n, f in (("lite", "repo/update_SWE_Bench/updated_parser_test_instance_dict.json"), ("verified", "repo/update_SWE_Bench/updated_parser_test_instance_dict_verified.json")):
    d = json.load(open(f))
    rp[f"parser_changed_{n}"] = len(d)
    rp[f"parser_changed_{n}_repos"] = dict(Counter(repo_of(i) for i in d))
    rp[f"parser_changed_{n}_ids_in_benchmark"] = sum(i in set(ids[n]) for i in d)
    # 빈 목록(주석이 비는) 사례
    rp[f"parser_changed_{n}_empty_F2P"] = sum(1 for i in d if not d[i]["FAIL_TO_PASS"])
    rp[f"parser_changed_{n}_median_P2P"] = sorted(len(d[i]["PASS_TO_PASS"]) for i in d)[len(d) // 2]
    # 주석이 바뀐 인스턴스와 보강 테스트 인스턴스의 겹침
    rp[f"overlap_parser_and_aug_{n}"] = len(set(d) & set(aug))

# 보강 테스트 내용 정적 특성
per = []
for i, v in aug.items():
    t = v["aug_test"]
    files = re.findall(r"^diff --git a/(\S+)", t, re.M)
    added = sum(1 for l in t.split("\n") if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in t.split("\n") if l.startswith("-") and not l.startswith("---"))
    per.append(dict(id=i, files=len(files), added=added, removed=removed, n_f2p=len(v["augFail2Pass"]),
                    non_test_file=sum(1 for f in files if "test" not in f.lower())))
rp["aug_static"] = dict(
    n=len(per),
    added_median=sorted(p["added"] for p in per)[len(per) // 2],
    added_max=max(p["added"] for p in per),
    removed_nonzero=sum(1 for p in per if p["removed"] > 0),
    removed_total=sum(p["removed"] for p in per),
    non_test_file_diffs=sum(1 for p in per if p["non_test_file"] > 0),
    f2p_median=sorted(p["n_f2p"] for p in per)[len(per) // 2],
    f2p_max=max(p["n_f2p"] for p in per),
    f2p_total=sum(p["n_f2p"] for p in per),
    multi_file=sum(1 for p in per if p["files"] > 1),
)

# 후보 생성 깔때기: 폴더·파일·인스턴스 수와 확정 36건이 어느 후보에서 왔는가
base = "data/gen/dir_generated_test_cases"
fun = {}
tot_cand = 0
tot_nonempty = 0
by_temp = defaultdict(set)   # 온도 -> 이름이 겹치는 확정 인스턴스
exact = set()


def fnames(t):
    return set(re.findall(r"^\+\s*(?:async\s+)?def (test\w*)", t, re.M))


aug_fn = {i: fnames(v["aug_test"]) for i, v in aug.items()}


def added_lines(t):
    return {l[1:].strip() for l in t.split("\n") if l.startswith("+") and not l.startswith("+++") and l[1:].strip()}


aug_add = {i: added_lines(v["aug_test"]) for i, v in aug.items()}
best_j = {i: 0.0 for i in aug}
for d in sorted(os.listdir(base)):
    dp = os.path.join(base, d)
    if not os.path.isdir(dp):
        continue
    temp = re.search(r"t(080|09|099)_", d).group(1)
    files = sorted(glob.glob(dp + "/*.json"))
    cnt = nonempty = 0
    ninst = 0
    for f in files:
        j = json.load(open(f))
        ninst = max(ninst, len(j))
        for i, t in j.items():
            cnt += 1
            ok = isinstance(t, str) and t.strip() != ""
            nonempty += ok
            if ok and i in aug:
                if t.strip() == aug[i]["aug_test"].strip():
                    exact.add(i)
                if aug_fn[i] & fnames(t):
                    by_temp[temp].add(i)
                a, b2 = aug_add[i], added_lines(t)
                if a or b2:
                    best_j[i] = max(best_j[i], len(a & b2) / len(a | b2))
    fun[d] = dict(files=len(files), instances_per_file=ninst, candidate_rows=cnt, nonempty=nonempty)
    tot_cand += cnt
    tot_nonempty += nonempty
rp["gen_funnel_by_dir"] = fun
rp["gen_candidate_rows_total"] = tot_cand
rp["gen_candidate_nonempty_total"] = tot_nonempty
rp["gen_candidate_nonempty_pct"] = round(100 * tot_nonempty / tot_cand, 1)
rp["aug_exact_match_in_gen_dirs"] = len(exact)
rp["aug_name_overlap_by_temp"] = {k: len(v) for k, v in sorted(by_temp.items())}
anyt = set().union(*by_temp.values())
rp["aug_name_overlap_any"] = len(anyt)
rp["aug_name_overlap_only_high_temp"] = len(anyt - by_temp["080"])
js = sorted(best_j.values())
rp["aug_best_candidate_jaccard"] = dict(median=round(js[len(js) // 2], 3), min=round(js[0], 3), max=round(js[-1], 3),
                                         ge_0_9=sum(j >= 0.9 for j in js), lt_0_5=sum(j < 0.5 for j in js), n=len(js))
rp["aug_no_new_test_function_in_diff"] = sum(1 for i in aug if not aug_fn[i])
OUT["repo_static"] = rp

json.dump(OUT, open("analysis/recompute_results.json", "w"), ensure_ascii=False, indent=1)

# 요약 출력
for sp in ("lite", "verified"):
    r = res_lb[sp]
    print(sp, {k: r[k] for k in ("n_agents", "n_paired", "unmatched_names", "position_changed", "paper_claim_changed",
          "competition_rank_changed", "agents_score_changed", "agents_score_increased", "sum_drop_patches",
          "paper_erroneous_patches", "drop_mean", "drop_max", "sum_orig_pass_patches", "pop_false_pass_rate_pct",
          "pop_false_pass_wilson_pct", "kendall_tau_b", "strict_swaps", "strict_swap_orig_gap_hist",
          "pairs_tie_broken", "pairs_tie_made", "adjacent_gap_le5_orig", "adjacent_gap_ge6_orig",
          "adjacent_gap_le5_upd", "adjacent_gap_ge6_upd", "all_pairs_gap_le5_orig", "all_pairs_gap_le5_upd",
          "adjacent_wilson_overlap_orig", "gap_needed_for_p_lt_0.05", "non_integer_grid")})
print(res_lb["verified"]["amazonq_vs_devlo"])
print(json.dumps(text, ensure_ascii=False, indent=0))
print(json.dumps(rp, ensure_ascii=False, indent=0)[:6000])
