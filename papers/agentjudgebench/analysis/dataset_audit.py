"""main_records.jsonl 감사: 토폴로지·호출 수, 난이도별 질의 길이, GT 인자 값의 질의 내 보존율,
순서 교환이 가능한 토폴로지의 비중. 모델 호출 없음, 표준 라이브러리만 사용."""
import json, re, sys, collections, statistics as st
path = sys.argv[1]; out = sys.argv[2]
recs = [json.loads(l) for l in open(path)]
res = {"n_records": len(recs)}
by = collections.defaultdict(list)
for r in recs: by[r["dag_type"]].append(r)
res["topology"] = {k: {"n": len(v),
    "len_mean": round(st.mean(len(x["expected_tool_calls"]) for x in v), 3),
    "len_dist": dict(sorted(collections.Counter(len(x["expected_tool_calls"]) for x in v).items()))}
    for k, v in sorted(by.items())}
res["len_overall"] = dict(sorted(collections.Counter(len(r["expected_tool_calls"]) for r in recs).items()))
res["tools_per_record"] = {"min": min(len(r["available_tools"]) for r in recs), "max": max(len(r["available_tools"]) for r in recs),
    "mean": round(st.mean(len(r["available_tools"]) for r in recs), 2)}
# 질의 길이
res["query_words_mean"] = {t: round(st.mean(len(r["query_" + t].split()) for r in recs), 1) for t in ("easy", "medium", "hard")}
# GT 인자 값 보존율 (문자열·숫자 값이 질의에 그대로 있는가)
def vals(r):
    out = []
    for c in r["expected_tool_calls"]:
        for k, v in (c.get("arguments") or {}).items():
            if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                s = str(v).strip().lower()
                if len(s) >= 2: out.append(s)
    return out
norm = lambda s: re.sub(r"[ ‑ ]", lambda m: {"‑": "-"}.get(m.group(), " "), s).lower()
tot = collections.Counter(); hit = collections.defaultdict(collections.Counter)
for r in recs:
    vs = vals(r)
    for t in ("easy", "medium", "hard"):
        q = norm(r["query_" + t])
        for v in vs:
            tot[t] += 1; hit[t][0] += (v in q)
res["gt_value_in_query_rate"] = {t: round(hit[t][0] / tot[t], 4) for t in tot}
res["gt_arg_values_counted"] = dict(tot)
# 같은 질의 반복(중복) 여부와 동일 GT 중복
res["dup_query_hard"] = len(recs) - len({r["query_hard"] for r in recs})
res["dup_gt_signature"] = len(recs) - len({json.dumps([c["name"] for c in r["expected_tool_calls"]]) + r["dag_type"] for r in recs})
# 형제 순서 교환이 존재할 수 있는 레코드 (토폴로지 라벨 + 길이 기준, 상한 추정)
def swappable(r):
    n = len(r["expected_tool_calls"]); d = r["dag_type"]
    if d == "fan_out": return n >= 3
    if d == "fan_in": return n >= 3
    if d == "diamond": return n >= 4
    return False
sw = {k: round(sum(swappable(x) for x in v) / len(v), 4) for k, v in by.items()}
res["swappable_upper_bound_by_topology"] = sw
res["swappable_upper_bound_overall"] = round(sum(swappable(r) for r in recs) / len(recs), 4)
# 위치별 일치 점수(교환 한 번일 때 pseq): 길이 n, 형제 둘 교환 -> (n-2)/n
res["pseq_after_one_sibling_swap"] = {n: round((n - 2) / n, 3) for n in (3, 4, 5)}
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
