"""DoVer 부록 표 7(GAIA 29건 라벨 불확실성 태그와 모델 출력)을 옮겨 적어 본문 주장(24/44/7/53%)을 재계산한다.
입력: paper/paper.txt 의 표 7 행, repo/misc/DoVer/Agents_Failure_Attribution/Who&When/Hand-Crafted/*.json (공개된 사본)
출력: table7_data.json, table7_results.json
실행: python3 -I analysis/table7_check.py
"""
import json, re, glob, os, random, itertools
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---- 1. 표 7 행 파싱 (pdftotext 레이아웃) ----
rows = []
txt = open(os.path.join(ROOT, "paper/paper.txt"), encoding="utf-8").read().splitlines()
start = next(i for i, l in enumerate(txt) if "Does GT Step" in l)
for l in txt[start:start + 40]:
    nums = re.findall(r"\d+", l)
    if len(nums) >= 14 and re.match(r"^\s*(20\s+)?\d+\s+[01]\s+[01]\s+[01]\s+[01]\s+[01]\s+\d", l):
        n = [int(x) for x in nums]
        if len(n) == 15:   # 쪽 번호 "20"이 앞에 붙은 행(WW ID 14)
            n = n[1:]
        rows.append(dict(ww_id=n[0], gt_uncertain=n[1], gt_looks_correct=n[2], multi_failure=n[3],
                         ambiguous_attr=n[4], api_flaky=n[5], trials=n[6], gt_step=n[7],
                         gpt4o=n[8:11], gpt5=n[11:14]))
assert len(rows) == 29, len(rows)
json.dump(rows, open(os.path.join(HERE, "table7_data.json"), "w"), indent=1)

# ---- 2. 공개 사본의 GT 단계와 대조 ----
hc = {}
for f in glob.glob(os.path.join(ROOT, "repo/misc/DoVer/Agents_Failure_Attribution/Who&When/Hand-Crafted/*.json")):
    d = json.load(open(f)); hc[int(os.path.basename(f).split(".")[0])] = d
uuid = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-")
gaia_ids = sorted(k for k, d in hc.items() if uuid.match(d["question_ID"]))
mismatch = [(r["ww_id"], r["gt_step"], hc[r["ww_id"]]["mistake_step"]) for r in rows if int(hc[r["ww_id"]]["mistake_step"]) != r["gt_step"]]
missing_gaia = [i for i in gaia_ids if i not in {r["ww_id"] for r in rows}]

# ---- 3. 정확도 (사례×실행 단위) ----
def acc(rs, key):
    hits = [sum(1 for p in r[key] if p == r["gt_step"]) for r in rs]
    return sum(hits), 3 * len(rs), hits

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return c - h, c + h

def fisher2(a, b, c, d):  # 양측 Fisher exact (a b / c d)
    n1, n2, k = a + b, c + d, a + c
    tot = comb(n1 + n2, k)
    p0 = comb(n1, a) * comb(n2, c) / tot
    p = 0
    for x in range(max(0, k - n2), min(n1, k) + 1):
        px = comb(n1, x) * comb(n2, k - x) / tot
        if px <= p0 + 1e-12: p += px
    return p

unc = [r for r in rows if r["gt_uncertain"]]
cer = [r for r in rows if not r["gt_uncertain"]]
res = {"n_rows": len(rows), "n_uncertain": len(unc), "n_certain": len(cer),
       "gt_mismatch_vs_public_copy": mismatch, "gaia_uuid_cases_in_public_copy": len(gaia_ids),
       "gaia_cases_not_in_table7": missing_gaia}
rng = random.Random(0)
for name, rs in [("uncertain", unc), ("certain", cer), ("all", rows)]:
    for m in ("gpt4o", "gpt5"):
        k, n, hits = acc(rs, m)
        lo, hi = wilson(k, n)
        # 사례 단위 군집 부트스트랩
        bs = []
        for _ in range(4000):
            s = [hits[rng.randrange(len(hits))] for _ in hits]
            bs.append(sum(s) / (3 * len(s)))
        bs.sort()
        res[f"{name}_{m}"] = dict(k=k, n_runs=n, acc=round(k / n, 4), wilson=[round(lo, 4), round(hi, 4)],
                                  cluster_boot95=[round(bs[100], 4), round(bs[3899], 4)],
                                  cases_with_any_hit=sum(1 for h in hits if h > 0), n_cases=len(rs))
# 불확실 대 확실(사례 단위: 3회 중 과반 적중 여부 말고, 적중 실행수 합으로 Fisher는 군집을 무시한 값임)
for m in ("gpt4o", "gpt5"):
    ku, nu, hu = acc(unc, m); kc, nc, hc_ = acc(cer, m)
    res[f"fisher_unc_vs_cer_runs_{m}"] = round(fisher2(ku, nu - ku, kc, nc - kc), 5)
    # 사례 수준(한 번이라도 적중)
    au = sum(1 for h in hu if h > 0); ac = sum(1 for h in hc_ if h > 0)
    res[f"fisher_unc_vs_cer_anyhit_{m}"] = round(fisher2(au, len(unc) - au, ac, len(cer) - ac), 5)
    # 사례 수준 순열 검정(사례별 적중 실행 수 평균 차이)
    obs = sum(hc_) / len(cer) - sum(hu) / len(unc)
    allh = hu + hc_; cnt = 0; N = 20000
    for _ in range(N):
        rng.shuffle(allh)
        d = sum(allh[len(unc):]) / len(cer) - sum(allh[:len(unc)]) / len(unc)
        if abs(d) >= abs(obs) - 1e-12: cnt += 1
    res[f"perm_case_level_{m}"] = dict(diff_cer_minus_unc_hits_per_case=round(obs, 3), p=round(cnt / N, 4))
# 층화: 시도(trial) 수 1 대 2 이상
for lab, sel in [("trials1", lambda r: r["trials"] == 1), ("trials2plus", lambda r: r["trials"] >= 2)]:
    for grp, rs in [("unc", unc), ("cer", cer)]:
        sub = [r for r in rs if sel(r)]
        if sub:
            res[f"strata_{lab}_{grp}"] = dict(n_cases=len(sub), gpt4o=acc(sub, "gpt4o")[:2], gpt5=acc(sub, "gpt5")[:2])
# GPT-5 대 GPT-4o 같은 사례 짝지음 (사례별 적중 실행 수 차이의 부호 검정)
for grp, rs in [("unc", unc), ("cer", cer), ("all", rows)]:
    d = [sum(1 for p in r["gpt5"] if p == r["gt_step"]) - sum(1 for p in r["gpt4o"] if p == r["gt_step"]) for r in rs]
    pos, neg = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
    n = pos + neg
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(pos, neg) + 1)) / 2 ** n) if n else 1.0
    res[f"sign_gpt5_vs_gpt4o_{grp}"] = dict(gpt5_better=pos, gpt4o_better=neg, ties=len(d) - n, p=round(p, 4))
# GPT-5 실행 간 일치(같은 단계를 3회 모두 냈는가): 불확실 사례에서 GPT-5가 일관되게 다른 단계를 고르는가
def consist(r, m): return len(set(r[m])) == 1
for grp, rs in [("unc", unc), ("cer", cer)]:
    res[f"all3_same_pred_{grp}"] = dict(gpt4o=sum(consist(r, "gpt4o") for r in rs), gpt5=sum(consist(r, "gpt5") for r in rs), n=len(rs))
# 예측이 GT보다 이른가 늦은가 (불확실 사례의 GPT-5)
for grp, rs in [("unc", unc), ("cer", cer)]:
    for m in ("gpt4o", "gpt5"):
        late = sum(1 for r in rs for p in r[m] if p > r["gt_step"]); early = sum(1 for r in rs for p in r[m] if p < r["gt_step"])
        res[f"pred_vs_gt_{grp}_{m}"] = dict(later=late, earlier=early, equal=sum(1 for r in rs for p in r[m] if p == r["gt_step"]))
# ---- 4. 태그 규칙과 본문 집계(9/5/7건) 대조 ----
# 열 "Does GT Step Look Correct?"는 값 1이 '명확한 오류가 없다'(표 6의 no obvious error)에 해당해 제목과 뜻이 반대로 쓰였다.
rule_ok = all(r["gt_uncertain"] == int(bool(r["gt_looks_correct"] or r["multi_failure"] or r["ambiguous_attr"])) for r in rows)
res["tag_rule_any_of_first_three_equals_uncertain_flag"] = rule_ok
res["among_uncertain_counts"] = dict(multi_trials_tag=sum(r["multi_failure"] for r in unc), ambiguous_attr=sum(r["ambiguous_attr"] for r in unc),
                                      no_clear_error_at_gt_col_is_1=sum(r["gt_looks_correct"] for r in unc), paper_text=dict(multi=9, ambiguous=5, no_clear_error=7))
res["among_certain_col2_is_1"] = sum(r["gt_looks_correct"] for r in cer)
res["trials_ge2"] = dict(uncertain=sum(1 for r in unc if r["trials"] >= 2), certain=sum(1 for r in cer if r["trials"] >= 2))
res["api_flaky_tag"] = dict(uncertain=sum(r["api_flaky"] for r in unc), certain=sum(r["api_flaky"] for r in cer))
# 표 6 손으로 옮긴 값: 시도가 2개 이상인 사례에서 WW GT 단계가 놓인 시도 번호(표 6의 시도 단계 범위와 GT 단계)
gt_trial = {3: 1, 9: 1, 11: 1, 20: 1, 27: 1, 37: 1, 41: 1, 46: 1, 47: 2, 51: 1, 56: 1, 58: 1}
res["gt_trial_index_among_multi_trial_cases(table6)"] = dict(n=len(gt_trial), in_trial1=sum(1 for v in gt_trial.values() if v == 1), in_trial2=sum(1 for v in gt_trial.values() if v == 2))
json.dump(res, open(os.path.join(HERE, "table7_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
