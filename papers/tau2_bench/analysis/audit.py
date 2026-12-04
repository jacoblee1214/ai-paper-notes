"""채점·종료 방식·사용자 시뮬레이터·과제 정정 감사 (저장된 궤적과 과제 JSON만 사용, 모델 호출 없음).
입력: .scratch/compact/*.json (extract.py), data/tasks_current/*.json (저장소 현재 과제).
출력: audit_results.json.  실행: tools/memguard.sh 1024 python3 -I analysis/audit.py"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

A = load_all()
out = {}
MODELS = ("gpt-4.1", "o4-mini", "claude-3.7", "gpt-4.1-mini")

WRITES = {"airline": {"update_reservation_flights", "cancel_reservation", "book_reservation", "update_reservation_baggages",
                      "update_reservation_passengers", "send_certificate"},
          "retail": {"exchange_delivered_order_items", "return_delivered_order_items", "modify_pending_order_items", "cancel_pending_order",
                     "modify_pending_order_address", "modify_user_address", "modify_pending_order_payment"}}


def canon_task(t):
    """기존 요약 형식(extract.py)이나 원본 과제 JSON을 같은 형태로 맞춘다."""
    if "action_names" in t:
        return dict(actions=[(n, json.dumps(a, sort_keys=True), r) for n, a, r in zip(t["action_names"], t["action_args"], t["action_req"])],
                    comm=t["communicate_info"] or [], basis=t["reward_basis"], nl=t["nl"] or [], instr=json.dumps(t["instr"], sort_keys=True))
    ec = t["evaluation_criteria"] or {}
    return dict(actions=[(a["name"], json.dumps(a["arguments"], sort_keys=True), a.get("requestor", "assistant")) for a in (ec.get("actions") or [])],
                comm=ec.get("communicate_info") or [], basis=ec.get("reward_basis"), nl=ec.get("nl_assertions") or [],
                instr=json.dumps(t["user_scenario"]["instructions"], sort_keys=True))

# ---------- 1. 무동작·상수 정책 기준선 ----------
base = {}
for dom in ("airline", "retail"):
    d = A[("gpt-4.1", dom, "default")]  # 논문 시점 과제(결과 파일에 내장)
    noop = [t["id"] for t in d["tasks"] if not (set(t["action_names"]) & WRITES[dom]) and not (t["communicate_info"] or [])]
    base[f"{dom}_paper_time"] = dict(n=len(d["tasks"]), noop_pass=len(noop), rate=round(len(noop) / len(d["tasks"]), 4),
                                      basis_counts={str(k): v for k, v in Counter(tuple(t["reward_basis"]) for t in d["tasks"]).items()},
                                      n_with_nl_in_basis=sum("NL_ASSERTION" in (t["reward_basis"] or []) for t in d["tasks"]))
    cur = json.load(open(ROOT / "data" / "tasks_current" / f"{dom}_tasks.json"))
    cn = [t for t in cur if not ({a["name"] for a in (t["evaluation_criteria"]["actions"] or [])} & WRITES[dom]) and not (t["evaluation_criteria"]["communicate_info"] or [])]
    base[f"{dom}_current"] = dict(n=len(cur), noop_pass=len(cn), rate=round(len(cn) / len(cur), 4),
                                   basis_counts={str(k): v for k, v in Counter(tuple(t["evaluation_criteria"]["reward_basis"]) for t in cur).items()},
                                   n_with_nl_in_basis=sum("NL_ASSERTION" in t["evaluation_criteria"]["reward_basis"] for t in cur))
    # 무동작 통과 과제에서 온 성공 비중 (모델별, 논문 시점 과제)
    ids = [t["id"] for t in d["tasks"]]
    noop_set = set(noop)
    for m in MODELS:
        if (m, dom, "default") not in A: continue
        _, M = reward_matrix(A[(m, dom, "default")], ids)
        mask = np.array([i in noop_set for i in ids])
        succ = M.sum(); succ_noop = M[mask].sum()
        base[f"{dom}_{m}"] = dict(pass1=round(float(M.mean()), 4), pass1_noop_tasks=round(float(M[mask].mean()), 4), pass1_other=round(float(M[~mask].mean()), 4),
                                  share_of_successes_from_noop_tasks=round(float(succ_noop / succ), 4),
                                  pass4=round(passk(M, 4), 4), pass4_noop_part=round(float(passk_task(M, 4)[mask].sum() / len(ids)), 4),
                                  const_policy_pass_k=round(len(noop) / len(ids), 4))
tel = A[("gpt-4.1", "telecom", "default")]
tr = [t for t in tel["tasks"] if "ACTION" in t["reward_basis"]]
base["telecom"] = dict(n=114, basis_counts={str(k): v for k, v in Counter(tuple(t["reward_basis"]) for t in tel["tasks"]).items()},
                       noop_pass=0, always_transfer_pass=len(tr), always_transfer_rate=round(len(tr) / 114, 4),
                       note="수정 가능한 94개는 생성기의 verify_task가 '골든 행동을 다 적용하기 전에는 해결 상태가 아님'을 확인하므로 무동작은 통과할 수 없다. 이관 20개는 ENV_ASSERTION이 '고쳐지지 않은 상태'를 요구하고 ACTION이 transfer 호출을 요구하므로 즉시 이관만 해도 통과한다(소스 manager.py·evaluator_env.py 정독, 실행하지 않음).")
# 이관 과제에서 단서: 어떤 부분과제가 이관을 만드나
out["baselines"] = base
tcnt = Counter()
for t in tr:
    core = t["id"].split("]", 1)[1].rsplit("[PERSONA", 1)[0].split("|")
    for c in core: tcnt[c] += 1
allc = Counter()
for t in tel["tasks"]:
    for c in t["id"].split("]", 1)[1].rsplit("[PERSONA", 1)[0].split("|"): allc[c] += 1
out["transfer_subtasks"] = {c: [n, allc[c]] for c, n in tcnt.most_common()}

# ---------- 2. 종료 방식과 실패의 모양 (텔레콤 default / no-user) ----------
def last_tok(s):
    u = s["last_user"] or ""
    return "STOP" if "###STOP###" in u else "TRANSFER" if "###TRANSFER###" in u else "OOS" if "OUT-OF-SCOPE" in u else "other"

term = []
for key, d in A.items():
    m, dom, mode = key
    if mode not in ("default", "no-user", "op", "no-user-op"): continue
    c = Counter(); n = 0
    for s in d["sims"]:
        c[(s["term"], last_tok(s), s["reward"])] += 1; n += 1
    term.append(dict(agent=m, domain=dom, mode=mode, n=n, counts={f"{a}|{b}|{int(r)}": v for (a, b, r), v in sorted(c.items())}))
out["termination"] = term

# 비이관(수정 가능) 과제에서 에이전트의 이관 호출과 성공
nt = {}
for key, d in A.items():
    m, dom, mode = key
    if not dom.startswith("telecom"): continue
    fixable = {t["id"] for t in d["tasks"] if "ACTION" not in t["reward_basis"]}
    transf = {t["id"] for t in d["tasks"] if "ACTION" in t["reward_basis"]}
    S = [s for s in d["sims"] if s["task_id"] in fixable]
    T = [s for s in d["sims"] if s["task_id"] in transf]
    called = [("transfer_to_human_agents" in s["a_calls"]) for s in S]
    fails = [s for s in S if s["reward"] == 0]
    f_called = sum("transfer_to_human_agents" in s["a_calls"] for s in fails)
    st = [s for s in fails if "transfer_to_human_agents" not in s["a_calls"]]
    nt[f"{m}|{dom}|{mode}"] = dict(
        fixable_sims=len(S), pass_fixable=round(float(np.mean([s["reward"] for s in S])), 4),
        agent_transferred_share=round(float(np.mean(called)), 4),
        pass_when_transferred=round(float(np.mean([s["reward"] for s, c in zip(S, called) if c])) if any(called) else float("nan"), 4),
        pass_when_not_transferred=round(float(np.mean([s["reward"] for s, c in zip(S, called) if not c])), 4),
        n_fail=len(fails), fail_with_transfer=f_called, fail_share_with_transfer=round(f_called / max(1, len(fails)), 4),
        fail_without_transfer_by_term=dict(Counter((s["term"], last_tok(s)) for s in st).most_common()) and {f"{a}|{b}": v for (a, b), v in Counter((s["term"], last_tok(s)) for s in st).most_common()},
        transfer_tasks_pass=round(float(np.mean([s["reward"] for s in T])), 4),
        transfer_tasks_agent_transferred=round(float(np.mean([("transfer_to_human_agents" in s["a_calls"]) for s in T])), 4))
out["telecom_transfer_behavior"] = nt

# ---------- 3. 이중 제어: 정답 계획에서 사용자 몫, 사용자 행동 유도 (default) ----------
coverage = {}
for m in ("gpt-4.1", "o4-mini", "claude-3.7"):
    d = A[(m, "telecom", "default")]
    T = {t["id"]: t for t in d["tasks"]}
    rows = []
    for s in d["sims"]:
        t = T[s["task_id"]]
        if "ACTION" in t["reward_basis"]: continue
        gold_user = {n for n, r in zip(t["action_names"], t["action_req"]) if r == "user"}
        gold_ag = {n for n, r in zip(t["action_names"], t["action_req"]) if r != "user"}
        user_done = gold_user <= set(s["u_calls"])
        ag_done = gold_ag <= set(s["a_calls"])
        rows.append((s["reward"], user_done, ag_done, len(gold_user), len(gold_ag), "transfer_to_human_agents" in s["a_calls"]))
    rows = np.array(rows, float)
    fail = rows[:, 0] == 0
    coverage[m] = dict(n_sims=len(rows), n_fail=int(fail.sum()),
                       fail_user_missing_some_gold_action=int((fail & (rows[:, 1] == 0)).sum()),
                       fail_user_did_all_gold_actions=int((fail & (rows[:, 1] == 1)).sum()),
                       fail_agent_missing_gold_agent_action=int((fail & (rows[:, 2] == 0)).sum()),
                       fail_all_gold_by_name_present=int((fail & (rows[:, 1] == 1) & (rows[:, 2] == 1)).sum()),
                       success_user_missing_some_gold_action=int((~fail & (rows[:, 1] == 0)).sum()),
                       mean_gold_user_actions=round(float(rows[:, 3].mean()), 2), mean_gold_agent_actions=round(float(rows[:, 4].mean()), 2),
                       frac_tasks_needing_user_action=round(float((rows[:, 3] > 0).mean()), 3), frac_tasks_needing_agent_write=round(float((rows[:, 4] > 0).mean()), 3))
    # 사용자 행동 수 구간별 pass^1 (과제 평균)
    byu = defaultdict(list)
    for t in d["tasks"]:
        if "ACTION" in t["reward_basis"]: continue
        gu = sum(r == "user" for r in t["action_req"])
        per = np.mean([s["reward"] for s in d["sims"] if s["task_id"] == t["id"]])
        byu[min(gu, 6)].append(per)
    coverage[m]["pass1_by_gold_user_actions"] = {str(k): [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(byu.items())}
out["dual_control_coverage"] = coverage

# ---------- 4. 상태 채점이 놓치는 것: 정답 외 쓰기(성공 궤적), 인자 불일치 ----------
side = {}
for key in (("gpt-4.1", "telecom", "default"), ("o4-mini", "telecom", "default"), ("claude-3.7", "telecom", "default"),
            ("gpt-4.1", "telecom", "no-user"), ("o4-mini", "telecom", "no-user")):
    d = A[key]
    T = {t["id"]: t for t in d["tasks"]}
    n_succ = 0; extra_agent = 0; extra_user = 0; names = Counter(); argmis = 0
    for s in d["sims"]:
        t = T[s["task_id"]]
        if s["reward"] != 1 or "ACTION" in t["reward_basis"]: continue
        n_succ += 1
        gold_names = {n for n in t["action_names"]}
        ag_w = [c for c in (s["a_calls"] if key[2] == "default" else s["a_calls"]) if c in AGENT_WRITE]
        ex = [c for c in ag_w if c not in gold_names]
        if ex: extra_agent += 1; names.update(ex)
        us_w = [c for c in (s["u_calls"] if key[2] == "default" else s["a_calls"]) if c in USER_WRITE]
        if [c for c in us_w if c not in gold_names]: extra_user += 1
    side[f"{key[0]}|{key[1]}|{key[2]}"] = dict(n_success_fixable=n_succ, with_agent_write_not_in_gold=extra_agent,
                                             share=round(extra_agent / max(1, n_succ), 4), extra_write_names=dict(names), with_user_write_not_in_gold=extra_user)
out["side_effects_in_successes"] = side

# ---------- 5. 사용자 시뮬레이터: 구조 위반 대리 지표, 표 2 통계 ----------
sim = []
for key, d in A.items():
    m, dom, mode = key
    if mode not in ("default", "op"): continue
    nu = sum(s["n_user_utt"] for s in d["sims"]); mixed = sum(s["mixed_user"] for s in d["sims"]); ucalls = sum(len(s["u_calls"]) for s in d["sims"])
    sim.append(dict(agent=m, domain=dom, mode=mode, sims=len(d["sims"]), user_messages_with_text=nu, user_tool_calls=ucalls,
                    user_turns_with_text_and_tool_call=mixed, mixed_agent_turns=sum(s["mixed_agent"] for s in d["sims"]),
                    agent_tool_errors_per_sim=round(float(np.mean([s["tool_errors"] for s in d["sims"]])), 3),
                    mean_msgs=round(float(np.mean([s["n_msgs"] for s in d["sims"]])), 1)))
out["user_sim_proxies"] = sim

T2 = {"airline": (100, 13, 34, 47), "retail": (50, 6, 14, 20), "telecom": (50, 3, 5, 8)}
t2 = {}
for k, (n, c, b, tot) in T2.items():
    t2[k] = dict(n=n, critical=c, benign=b, total=tot, total_wilson=[round(x, 3) for x in wilson(tot, n)], critical_wilson=[round(x, 3) for x in wilson(c, n)],
                 sum_check=(c + b == tot))
def fisher(a, na, b, nb):
    return float(stats.fisher_exact([[a, na - a], [b, nb - b]])[1])
cmp = {}
cmp["total telecom vs retail"] = dict(p=fisher(8, 50, 20, 50)); cmp["total telecom vs airline"] = dict(p=fisher(8, 50, 47, 100))
cmp["critical telecom vs retail"] = dict(p=fisher(3, 50, 6, 50)); cmp["critical telecom vs airline"] = dict(p=fisher(3, 50, 13, 100))
cmp["critical telecom vs (retail+airline pooled)"] = dict(p=fisher(3, 50, 19, 150))
adj = holm([v["p"] for v in cmp.values()])
for (k, v), a in zip(cmp.items(), adj): v["p"] = round(v["p"], 4); v["p_holm_5"] = round(a, 4)
out["table2_stats"] = dict(rows=t2, comparisons=cmp,
                            note="어노테이션은 gpt-4.1(에이전트)-gpt-4.1(사용자) 대화, 어노테이터 2명, 판정 일치도·분쟁 해소 방식 미보고. 부록 E 오류 유형 합은 retail 11+3+2+4=20, airline 11+19+15+2=47로 표 2 총합과 일치하나 E.1은 '세 가지'라 쓰고 네 가지를 나열.")

# ---------- 6. 과제 정정: 논문 시점 vs 현재 ----------
fix = {}
for dom in ("airline", "retail", "telecom"):
    d = A[("gpt-4.1", dom, "default")]
    cur = {t["id"]: t for t in json.load(open(ROOT / "data" / "tasks_current" / f"{dom}_tasks.json"))}
    diff = defaultdict(list); status = {}
    for t in d["tasks"]:
        c = cur.get(t["id"])
        if c is None: status[t["id"]] = "missing"; diff["missing"].append(t["id"]); continue
        a, b = canon_task(t), canon_task(c)
        flags = []
        for f in ("actions", "comm", "basis", "nl", "instr"):
            if a[f] != b[f]: flags.append(f)
        status[t["id"]] = flags
        for f in flags: diff[f].append(t["id"])
    FIXF = ("actions", "comm", "instr")  # 정정으로 볼 필드(basis는 retail에서 COMMUNICATE→NL_ASSERTION로 일괄 바뀌어 제외, nl은 논문 시점 보상에 쓰이지 않음)
    n_gold = sum(1 for v in status.values() if v == "missing" or any(f in v for f in ("actions", "comm")))
    n_fix = sum(1 for v in status.values() if v == "missing" or any(f in v for f in FIXF))
    n_any = sum(1 for v in status.values() if v)
    fix[dom] = dict(n=len(d["tasks"]), differ_gold_actions_or_comm=n_gold, differ_actions_comm_or_instr=n_fix, differ_any_field=n_any,
                    by_field={f: len(v) for f, v in diff.items()}, status=status)
    changed = [i for i, v in status.items() if v == "missing" or any(f in v for f in FIXF)]
    changed_gold = [i for i, v in status.items() if v == "missing" or any(f in v for f in ("actions", "comm"))]
    # 변경/미변경 과제 부분집합에서 pass^1
    sub = {}
    for m in MODELS:
        if (m, dom, "default") not in A: continue
        ids = [t["id"] for t in d["tasks"]]
        _, M = reward_matrix(A[(m, dom, "default")], ids)
        mask = np.array([i in set(changed) for i in ids])
        pc = M.mean(1)
        mg = np.array([i in set(changed_gold) for i in ids])
        sub[m] = dict(gold_changed_pass1=round(float(pc[mg].mean()), 4) if mg.sum() else None, gold_changed_n=int(mg.sum()),
                      gold_unchanged_pass1=round(float(pc[~mg].mean()), 4) if (~mg).sum() else None,
                      pass1_changed=round(float(pc[mask].mean()), 4) if mask.sum() else None, n_changed=int(mask.sum()),
                      pass1_unchanged=round(float(pc[~mask].mean()), 4) if (~mask).sum() else None, n_unchanged=int((~mask).sum()),
                      pass4_changed=round(float(passk_task(M, 4)[mask].mean()), 4) if mask.sum() else None,
                      pass4_unchanged=round(float(passk_task(M, 4)[~mask].mean()), 4) if (~mask).sum() else None)
        if mask.sum() and (~mask).sum():
            # 독립 두 표본 부트스트랩: 미변경 - 변경
            a = pc[~mask]; b = pc[mask]
            ba = RNG.integers(0, len(a), (B, len(a))); bb = RNG.integers(0, len(b), (B, len(b)))
            dd = a[ba].mean(1) - b[bb].mean(1)
            sub[m].update(diff_unchanged_minus_changed=round(float(a.mean() - b.mean()), 4), lo=round(float(np.quantile(dd, .025)), 4), hi=round(float(np.quantile(dd, .975)), 4))
    fix[dom]["subset"] = sub
out["task_fixes"] = fix

# ---------- 7. 사용자가 끝냈다고 했는데(STOP) 오라클 보상이 0인 비율 (사용자 인식 대 상태 오라클) ----------
stop = []
for key, d in A.items():
    m, dom, mode = key
    if mode != "default": continue
    T = {t["id"]: t for t in d["tasks"]}
    S = [s for s in d["sims"] if "ACTION" not in T[s["task_id"]]["reward_basis"]]
    st = [s for s in S if last_tok(s) == "STOP"]
    z = [s for s in st if s["reward"] == 0]
    stop.append(dict(agent=m, domain=dom, n_sims_scored_by_state=len(S), n_user_stop=len(st), n_stop_reward0=len(z),
                     p_reward0_given_stop=round(len(z) / max(1, len(st)), 4), share_of_all_sims=round(len(z) / len(S), 4),
                     wilson=[round(x, 3) for x in wilson(len(z), max(1, len(st)))]))
out["user_stop_vs_oracle"] = stop

json.dump(out, open(Path(__file__).resolve().parent / "audit_results.json", "w"), ensure_ascii=False, indent=1)
print("ok")
