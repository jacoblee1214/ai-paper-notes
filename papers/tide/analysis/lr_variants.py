"""LR 정의 세 가지를 작은 손 사례로 비교한다(공식 코드는 실행하지 않고, 읽은 논리를 표준 라이브러리로 다시 썼다).
  paper_eq  : 식 2-4의 정의를 그대로(연속 반복 주기의 길이 합)
  alg1      : 부록 C.3 알고리즘 1 의사코드를 문자 그대로
  code      : 공식 저장소 utils/analysis_files/analysis.py identify_error_atomic_actions 의 논리(커밋 02bf8f5)
입력: states = [s_0..s_T] (T+1개, 알고리즘 1은 s_t를 해시), acts = [a_0..a_{T-1}].
code 는 step별 (observation, action)을 쓰므로 obs_t=s_t, act_t=a_t, n=T 로 둔다(마지막 상태 s_T는 step이 아님)."""
import json
from pathlib import Path

def has_nested(seg_states):
    return len(set(seg_states[:-1])) != len(seg_states)-1 or False

def alg1(states, acts):
    H = {}; lprev = None; tend = -1; L = 0
    seq = list(zip(states, acts+[None]))
    for t, s in enumerate(states):
        if s in H:
            i = H[s]
            lcurr = tuple(zip(states[i:t], acts[i:t]))
            nested = len(set(states[i:t])) != (t-i)  # 사이클 내부에 상태 중복
            if not nested:
                if i == tend and lcurr == lprev: L += t-i
                lprev = lcurr; tend = t
        H[s] = t
    return L, len(acts)

def code(states, acts):
    obs = states[:len(acts)]; n = len(obs); rep = 0; i = 0
    while i < n:
        found = False; end = -1
        for j in range(i+1, n):
            if obs[j] == obs[i]:
                if len(set(obs[i:j])) == j-i: found = True; end = j
                break
        if found:
            ln = end-i
            if end+ln <= n and obs[i:end] == obs[end:end+ln] and acts[i:end] == acts[end:end+ln]:
                rep += ln
            i = end
        else:
            i += 1
    return rep, n

def paper_eq(period, start, total_len):
    reps = (total_len-start)//period - 1
    return max(reps, 0)*period, total_len

cases = {
 "단일 상태 정지(같은 행동 4번): s s s s s": (list("sssss"), ["a"]*4),
 "2주기 반복 B C B C B C (시작 A)": (list("ABCBCBC"), ["x", "p", "q", "p", "q", "p", "q"][:6]),
 "3주기 반복 x y z x y z x y z": (list("xyzxyzxyz"), ["a", "b", "c"]*3 if False else ["a","b","c","a","b","c","a","b"]),
 "같은 상태 다른 행동 s s(a) s(b)": (list("sss"), ["a", "b"]),
 "한 번만 돌아옴 A B A": (list("ABA"), ["p", "q"]),
}
res = {}
for name, (st, ac) in cases.items():
    assert len(ac) == len(st)-1, name
    res[name] = {"alg1_loop_steps": alg1(st, ac)[0], "code_loop_steps": code(st, ac)[0], "steps": len(ac)}
# 식 2-4 기준 손 계산. 코드는 step(행동 직전 관측)만 보므로 마지막 상태 s_T 를 포함하지 않는다.
res["_expected_by_eq4_hand"] = {"단일 상태 정지(같은 행동 4번): s s s s s": 3, "2주기 반복 B C B C B C (시작 A)": "4(최종 상태까지 보면) 또는 2(코드처럼 step 6개만 보면)",
                                 "3주기 반복 x y z x y z x y z": 3, "같은 상태 다른 행동 s s(a) s(b)": 0, "한 번만 돌아옴 A B A": 0}
Path(__file__).with_name("lr_variants_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
