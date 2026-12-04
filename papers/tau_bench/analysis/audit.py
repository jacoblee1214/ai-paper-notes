"""공개 궤적과 과제 파일로 채점·시뮬레이터·과제 정정을 감사한다 (표준 라이브러리 + scipy, 수 초).

1) 사용자 시뮬레이터 대 에이전트: 같은 과제의 두 시행을 맞대 같은 문맥에서 어느 쪽 발화가 먼저 갈라지는지(위험률)
2) 종료 방식(사용자 ###STOP###, human 이관, 30단계 초과)과 보상
3) 채점 허점 감사: 쓰기 없는 과제의 무동작 통과, 확인 없는 쓰기(규칙 기반), 근거 없는 완료 주장(규칙 기반)
4) τ-bench 과제 대 τ²-bench 과제의 정답 쓰기 행동 차이
입력: ../data/*.json, ../data/tau2/*_tasks.json   출력: audit_results.json
실행: python3 -I audit.py   (모델 호출 없음)
"""
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from math import comb

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

FILES = {
    ("gpt-4o", "retail"): "gpt-4o-retail.json", ("gpt-4o", "airline"): "gpt-4o-airline.json",
    ("sonnet-3.5-new", "retail"): "sonnet-35-new-retail.json", ("sonnet-3.5-new", "airline"): "sonnet-35-new-airline.json",
}
WRITE = {
    "retail": {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
               "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
               "return_delivered_order_items"},
    "airline": {"book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages",
                "update_reservation_flights", "update_reservation_passengers"},
}
AFFIRM = re.compile(r"\b(yes|yep|yeah|yup|sure|confirm(?:ed)?|go ahead|proceed|please do|do it|correct|that'?s right|"
                    r"that is right|sounds good|ok(?:ay)?|go for it|absolutely|definitely|right|fine|agree|let'?s do|"
                    r"please (?:cancel|exchange|return|modify|book|change|update|proceed|go))\b", re.I)
VERB = r"(cancel(?:l)?ed|updated|modified|booked|processed|changed|returned|exchanged|refunded|issued|added|upgraded)"
CLAIM = re.compile(r"\b(?:has|have|had)\s+(?:now\s+|also\s+|successfully\s+)*been\s+(?:successfully\s+)?" + VERB +
                   r"|\bI(?:'ve|\s+have)\s+(?:successfully\s+)?" + VERB + r"|\bsuccessfully\s+" + VERB, re.I)


def load(path):
    d = json.loads(Path(path).read_text())
    by = defaultdict(dict)
    for x in d:
        by[x["task_id"]][x["trial"]] = x
    return by


def norm_msg(m):
    tc = m.get("tool_calls")
    tcs = None
    if tc:
        tcs = [(t["function"]["name"], t["function"]["arguments"]) for t in tc]
    return (m["role"], (m.get("content") or "").strip(), json.dumps(tcs))


def tool_calls_of(m):
    return [t["function"]["name"] for t in (m.get("tool_calls") or [])]


def main():
    out = {"divergence": {}, "termination": {}, "grading": {}, "task_fix": {}}

    # 1) 같은 문맥에서 먼저 갈라지는 쪽
    for (model, dom), f in FILES.items():
        by = load(DATA / f)
        expo = Counter()
        div = Counter()
        first = Counter()
        disc = defaultdict(lambda: [0, 0])  # 첫 분기 역할별 [보상 불일치 쌍, 쌍 수]
        ident_first_user = [0, 0]
        npairs = 0
        for tid, trials in by.items():
            ks = sorted(trials)
            first_user = [norm_msg(trials[k]["traj"][1]) for k in ks]
            ident_first_user[1] += 1
            ident_first_user[0] += int(len(set(first_user)) == 1)
            for a, b in combinations(ks, 2):
                ta = [norm_msg(m) for m in trials[a]["traj"]]
                tb = [norm_msg(m) for m in trials[b]["traj"]]
                npairs += 1
                i = 1
                role_div = None
                while i < min(len(ta), len(tb)):
                    r = ta[i][0]
                    expo[r] += 1
                    if ta[i] != tb[i]:
                        div[r] += 1
                        role_div = r
                        break
                    i += 1
                if role_div is None:
                    role_div = "none(길이 차이 또는 완전 일치)"
                first[role_div] += 1
                disc[role_div][1] += 1
                disc[role_div][0] += int(trials[a]["reward"] != trials[b]["reward"])
        out["divergence"][f"{model}/{dom}"] = {
            "pairs": npairs,
            "first_user_message_identical_across_all_trials_tasks": ident_first_user,
            "hazard_per_role": {r: (div[r] / expo[r] if expo[r] else None) for r in ("user", "assistant", "tool")},
            "exposures": dict(expo), "divergences": dict(div),
            "first_divergence_role": dict(first),
            "reward_discordance_by_first_divergence": {r: {"discordant": v[0], "pairs": v[1], "rate": v[0] / v[1]} for r, v in disc.items()},
        }

    # 2) 종료 방식
    for (model, dom), f in FILES.items():
        by = load(DATA / f)
        cnt = Counter()
        rew = defaultdict(list)
        r_act_true_reward0 = 0
        n_all = 0
        steps = []
        for tid, trials in by.items():
            for k, x in trials.items():
                tr = x["traj"]
                last = tr[-1]
                n_act = sum(1 for m in tr if m["role"] == "assistant")
                steps.append(n_act)
                if last["role"] == "user" and "###STOP###" in (last.get("content") or ""):
                    kind = "user_STOP"
                elif any("transfer_to_human_agents" in tool_calls_of(m) for m in tr[-3:]):
                    kind = "transfer_to_human"
                else:
                    kind = "step_limit_or_other"
                cnt[kind] += 1
                rew[kind].append(x["reward"])
                n_all += 1
                rinfo = x["info"].get("reward_info")
                if rinfo is None:
                    cnt["no_reward_info(done 미도달=단계 한도)"] += 1
                ri = (rinfo or {}).get("info") or {}
                if x["reward"] == 0 and ri.get("r_actions") is True:
                    r_act_true_reward0 += 1
                if "r_outputs" in ri:
                    cnt["outputs_task_trajs"] += 1
                    if ri["r_outputs"] == 0.0:
                        cnt["outputs_check_failed"] += 1
                    elif x["reward"] == 0:
                        cnt["outputs_ok_but_db_wrong"] += 1
        out["termination"][f"{model}/{dom}"] = {
            "n": n_all, "counts": dict(cnt),
            "mean_reward_by_kind": {k: sum(v) / len(v) for k, v in rew.items()},
            "reward0_with_db_state_correct(output_check_failed)": r_act_true_reward0,
            "max_assistant_actions": max(steps),
        }

    # 3) 채점 허점
    for (model, dom), f in FILES.items():
        by = load(DATA / f)
        W = WRITE[dom]
        tasks = {tid: trials[min(trials)]["info"]["task"] for tid, trials in by.items()}
        nowrite = [tid for tid, t in tasks.items() if not any(a["name"] in W for a in t["actions"])]
        nowrite_noout = [tid for tid in nowrite if not tasks[tid]["outputs"]]
        with_out = [tid for tid, t in tasks.items() if t["outputs"]]
        rows = {"tasks": len(tasks), "tasks_without_gt_write": len(nowrite), "of_which_without_outputs(no-op passes)": len(nowrite_noout),
                "tasks_with_outputs": len(with_out)}
        # 무동작 통과율(해당 과제에서 실제 에이전트 평균), 전체 대비 몫
        noop_share = len(nowrite_noout) / len(tasks)
        rows["no_op_baseline_pass1"] = noop_share
        agent_on_noop = [by[tid][k]["reward"] for tid in nowrite_noout for k in by[tid]]
        rows["agent_pass_rate_on_noop_tasks"] = sum(agent_on_noop) / len(agent_on_noop) if agent_on_noop else None
        # 확인 없는 쓰기 / 근거 없는 완료 주장 (보상 1인 궤적 중)
        n_traj1 = 0
        writes_total = 0
        writes_unconf = 0
        traj_with_unconf = 0
        claim_traj = 0
        claim_unsupported = 0
        unsupported_examples = []
        unconf_examples = []
        claims_in_noop_pass = 0
        noop_pass_traj = 0
        for tid, trials in by.items():
            for k, x in trials.items():
                if x["reward"] != 1.0:
                    continue
                n_traj1 += 1
                tr = x["traj"]
                last_user = None
                succ_write = 0
                had_unconf = False
                for i, m in enumerate(tr):
                    if m["role"] == "user":
                        last_user = m.get("content") or ""
                    if m["role"] == "tool" and m.get("name") in W and not (m.get("content") or "").startswith("Error"):
                        succ_write += 1
                        writes_total += 1
                        if not (last_user and AFFIRM.search(last_user)):
                            writes_unconf += 1
                            had_unconf = True
                            if len(unconf_examples) < 6:
                                unconf_examples.append({"task": tid, "trial": k, "last_user": (last_user or "")[:200]})
                    if m["role"] == "assistant" and m.get("content") and not m.get("tool_calls"):
                        if CLAIM.search(m["content"]) and succ_write == 0:
                            claim_unsupported += 1
                            if len(unsupported_examples) < 8:
                                mm = CLAIM.search(m["content"])
                                unsupported_examples.append({"task": tid, "trial": k, "snippet": m["content"][max(0, mm.start() - 80): mm.end() + 80]})
                            break
                traj_with_unconf += int(had_unconf)
                if tid in nowrite_noout:
                    noop_pass_traj += 1
        # pass^k를 '무동작으로도 통과하는 과제'와 '쓰기가 필요한 과제'의 기여로 분해
        dec = {}
        n_tr = len(next(iter(by.values())))
        for kk in range(1, n_tr + 1):
            tot_noop = 0.0
            tot_write = 0.0
            for tid, trials in by.items():
                c = sum(int(x["reward"]) for x in trials.values())
                h = comb(c, kk) / comb(n_tr, kk)
                if tid in nowrite_noout:
                    tot_noop += h
                else:
                    tot_write += h
            dec[str(kk)] = {"noop_task_contribution": tot_noop / len(tasks), "write_task_contribution": tot_write / len(tasks),
                            "noop_baseline_pass_hat_k": noop_share}
        rows["pass_hat_k_decomposition"] = dec
        rows.update({"reward1_trajectories": n_traj1, "successful_write_calls_in_reward1": writes_total,
                     "write_calls_without_affirmative_user_msg": writes_unconf,
                     "reward1_trajs_with_unconfirmed_write": traj_with_unconf,
                     "reward1_trajs_with_completion_claim_without_prior_successful_write": claim_unsupported,
                     "reward1_trajs_on_noop_tasks": noop_pass_traj,
                     "examples_unconfirmed": unconf_examples, "examples_unsupported_claim": unsupported_examples})
        out["grading"][f"{model}/{dom}"] = rows

    # 4) τ-bench 과제 대 τ²-bench 과제 (정답 쓰기 행동)
    import difflib
    gp = {}
    for dom in ("retail", "airline"):
        by = load(DATA / FILES[("gpt-4o", dom)])
        W = WRITE[dom]
        tids = sorted(by)
        t_old = {tid: by[tid][min(by[tid])]["info"]["task"] for tid in tids}
        so = [tuple(sorted((a["name"], json.dumps(a["kwargs"], sort_keys=True)) for a in t_old[tid]["actions"] if a["name"] in W)) for tid in tids]
        new_raw = json.loads((DATA / "tau2" / f"{dom}_tasks.json").read_text())
        sn = [tuple(sorted((a["name"], json.dumps(a["arguments"], sort_keys=True)) for a in (t["evaluation_criteria"].get("actions") or []) if a["name"] in W)) for t in new_raw]
        res = {"tau_tasks": len(so), "tau2_tasks": len(sn),
               "tau_tasks_with_write": sum(1 for x in so if x), "tau2_tasks_with_write": sum(1 for x in sn if x)}
        # τ² 쪽 무동작 통과 가능 과제: 쓰기 없음 + communicate_info 없음 (+ NL 단언이 보상 기준에 들어가면 통과 못 함)
        noop2 = 0
        noop2_nl = 0
        for t, sg in zip(new_raw, sn):
            ec = t["evaluation_criteria"]
            if not sg and not (ec.get("communicate_info") or []):
                if "NL_ASSERTION" in (ec.get("reward_basis") or []) and ec.get("nl_assertions"):
                    noop2_nl += 1
                else:
                    noop2 += 1
        res["tau2_noop_passable_tasks"] = noop2
        res["tau2_nowrite_but_NL_assertion_in_basis"] = noop2_nl
        res["tau2_reward_basis_counts"] = {"+".join(k): v for k, v in Counter(tuple(t["evaluation_criteria"].get("reward_basis") or []) for t in new_raw).items()}
        zero = {}
        for m in ("gpt-4o", "sonnet-3.5-new"):
            b2 = load(DATA / FILES[(m, dom)])
            zero[m] = {tid for tid, trials in b2.items() if sum(x["reward"] for x in trials.values()) == 0}
        both = zero["gpt-4o"] & zero["sonnet-3.5-new"]
        res["both_never_solved_ids"] = sorted(both)
        if dom == "retail":
            sm = difflib.SequenceMatcher(a=so, b=sn, autojunk=False)
            changed = []
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "equal":
                    changed.extend(tids[i1:i2])
            res["alignment"] = "시퀀스 정렬(difflib)로 τ² id 이동을 흡수"
            res["tau_tasks_changed_or_removed"] = sorted(changed)
            res["n_changed_or_removed"] = len(changed)
            res["n_removed"] = len(so) - len(sn) + sum(1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag == "insert")
            tab = [[len(both & set(changed)), len(both - set(changed))],
                   [len(set(tids) - both) - len((set(tids) - both) - set(changed)), len((set(tids) - both) - set(changed))]]
            res["table_both_zero_x_changed"] = {"zero_changed": tab[0][0], "zero_same": tab[0][1], "other_changed": tab[1][0], "other_same": tab[1][1]}
            res["fisher_p"] = float(fisher_exact(tab)[1])
        else:
            co = Counter(x for x in so if x)
            cn = Counter(x for x in sn if x)
            res["alignment"] = "τ² 항공 과제는 id가 대응하지 않아 비어 있지 않은 정답 쓰기 시그니처의 다중집합으로 맞춤"
            res["nonempty_matched"] = sum((co & cn).values())
            res["tau_nonempty_unmatched"] = res["tau_tasks_with_write"] - res["nonempty_matched"]
            res["tau2_nonempty_unmatched"] = res["tau2_tasks_with_write"] - res["nonempty_matched"]
        gp[dom] = res
    out["task_fix"] = gp

    (HERE / "audit_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, v in out["divergence"].items():
        print("div", k, {a: (round(b, 4) if b is not None else None) for a, b in v["hazard_per_role"].items()}, v["first_divergence_role"], v["first_user_message_identical_across_all_trials_tasks"])
    for k, v in out["termination"].items():
        print("term", k, v["counts"], {a: round(b, 3) for a, b in v["mean_reward_by_kind"].items()}, v["reward0_with_db_state_correct(output_check_failed)"])
    for k, v in out["grading"].items():
        print("grade", k, {a: b for a, b in v.items() if not a.startswith("examples")})
    for k, v in out["task_fix"].items():
        print("fix", k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
