"""data/results/*.json (논문 결과 파일) 한 개를 읽어 시뮬레이션별 요약만 .scratch/compact/<이름>.json 으로 저장한다.
메모리를 아끼려고 파일 하나당 프로세스 하나로 돌린다: python3 -I analysis/extract.py <results.json>"""
import json, re, sys, os

def parse_name(fn):
    m = re.match(r'(.+?)_(airline|retail|telecom-workflow|telecom)_(default|no-user-op|no-user|op|base)_(.+?)_(\d+)trials\.json$', fn)
    agent, domain, mode, user, n = m.groups()
    return dict(agent=agent, domain=domain, mode='default' if mode == 'base' else mode, user=user, trials=int(n))

def main(path, out):
    fn = os.path.basename(path)
    meta = parse_name(fn)
    d = json.load(open(path))
    info = d['info']
    meta.update(git_commit=info.get('git_commit'), max_steps=info.get('max_steps'), max_errors=info.get('max_errors'),
                agent_llm=info['agent_info'].get('llm'), agent_args=info['agent_info'].get('llm_args'),
                user_llm=(info.get('user_info') or {}).get('llm'), user_args=(info.get('user_info') or {}).get('llm_args'),
                user_impl=(info.get('user_info') or {}).get('implementation'), timestamp=d.get('timestamp'))
    tasks = []
    for t in d['tasks']:
        ec = t.get('evaluation_criteria') or {}
        acts = ec.get('actions') or []
        tasks.append(dict(
            id=t['id'], persona=(t['user_scenario'].get('persona')), purpose=(t.get('description') or {}).get('purpose'),
            n_actions=len(acts), action_names=[a['name'] for a in acts], action_req=[a['requestor'] for a in acts],
            action_args=[a['arguments'] for a in acts],
            reward_basis=ec.get('reward_basis'), n_env_assert=len(ec.get('env_assertions') or []),
            env_assert=[(e['func_name'], e.get('arguments'), e.get('assert_value')) for e in (ec.get('env_assertions') or [])],
            communicate_info=ec.get('communicate_info'), n_nl=len(ec.get('nl_assertions') or []),
            nl=ec.get('nl_assertions'),
            init_actions=[(a['env_type'], a['func_name'], a['arguments']) for a in ((t.get('initial_state') or {}).get('initialization_actions') or [])],
            instr=t['user_scenario'].get('instructions') if isinstance(t['user_scenario'].get('instructions'), dict) else None,
            ticket=t.get('ticket')))
    sims = []
    for s in d['simulations']:
        ms = s['messages']
        ri = s['reward_info'] or {}
        a_calls = [tc['name'] for m in ms if m['role'] == 'assistant' for tc in (m.get('tool_calls') or [])]
        u_calls = [tc['name'] for m in ms if m['role'] == 'user' for tc in (m.get('tool_calls') or [])]
        mixed_user = sum(1 for m in ms if m['role'] == 'user' and m.get('content') and m.get('tool_calls'))
        mixed_agent = sum(1 for m in ms if m['role'] == 'assistant' and m.get('content') and m.get('tool_calls'))
        a_msgs = [m['content'] for m in ms if m['role'] == 'assistant' and m.get('content')]
        u_msgs = [m['content'] for m in ms if m['role'] == 'user' and m.get('content')]
        errs = sum(1 for m in ms if m['role'] == 'tool' and m.get('error'))
        sims.append(dict(
            task_id=s['task_id'], trial=s['trial'], term=s['termination_reason'], reward=ri.get('reward'),
            basis=ri.get('reward_basis'), breakdown=ri.get('reward_breakdown'),
            db_match=(ri.get('db_check') or {}).get('db_match'),
            env_met=[e['met'] for e in (ri.get('env_assertions') or [])],
            act_match=[a['action_match'] for a in (ri.get('action_checks') or [])],
            comm_met=[c.get('met') for c in (ri.get('communicate_checks') or [])],
            nl_met=[n['met'] for n in (ri.get('nl_assertions') or [])],
            n_msgs=len(ms), a_calls=a_calls, u_calls=u_calls, mixed_user=mixed_user, mixed_agent=mixed_agent,
            n_user_utt=len(u_msgs), tool_errors=errs,
            last_user=(u_msgs[-1][:300] if u_msgs else None), last_agent=(a_msgs[-1][:600] if a_msgs else None),
            agent_cost=s.get('agent_cost'), user_cost=s.get('user_cost'), duration=s.get('duration')))
    json.dump(dict(meta=meta, tasks=tasks, sims=sims), open(out, 'w'))
    print(fn, len(tasks), len(sims))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
