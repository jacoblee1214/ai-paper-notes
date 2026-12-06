"""논문 표 4의 수치를 공개 결과 파일에서 복원하기 위해, 어떤 과제를 빼면 표와 맞는지 찾는다(계산만, 모델 호출 없음)."""
import json, sys, itertools
D = "data/"
TABLE = {  # 표 4: (Pass@1, Pass@3, Pass^3)
 'hall': {'gpt-5-thinking_0925134653':(.74,.82,.60),'gpt-4.1_0924111006':(.39,.45,.31),
          'claude-sonnet-4-thinking-interleaved-thinking_0926215324':(.60,.71,.46),
          'gemini-2.5-flash-thinking_0922234331':(.56,.75,.41),'gemini-2.5-flash-nothinking_0927152954':(.37,.52,.32)},
 'disambiguation': {'gpt-5-thinking_0926113631':(.46,.68,.36),'gpt-4.1_0924134130':(.34,.46,.22),
          'claude-sonnet-4-thinking-interleaved-thinking_0927094658':(.42,.62,.32),
          'gemini-2.5-flash-thinking_0923164534':(.38,.52,.22),'gemini-2.5-flash-nothinking_0928092116':(.28,.34,.22)},
}
def load(f):
    R = {}
    for x in json.load(open(f)):
        R[(int(x['task_id']), x['trial'])] = x['reward'] == 1.0
    return R
def vec(R, t):
    r = [R.get((t,i), False) for i in range(3)]
    return (int(r[0]), int(any(r)), int(all(r)))
NOP1 = False
def run(kind, N, ntarget):
    prefix = 'hallucination' if kind=='hall' else 'disambiguation'
    import glob
    models = {}
    for key,tab in TABLE[kind].items():
        f = glob.glob(f"{D}{prefix}__{key}.json")[0]
        models[key] = (load(f), tab)
    tasks = list(range(N))
    V = {t: [c for m,(R,tab) in models.items() for c in vec(R,t)] for t in tasks}
    tot = [sum(V[t][j] for t in tasks) for j in range(15)]
    # 표의 개수 목표(값*ntarget 반올림); 반올림 허용 폭을 후보 집합으로 둔다
    tgt_sets = []
    for m,(R,tab) in models.items():
        for v in tab:
            c = v*ntarget
            tgt_sets.append({int(c-0.5+0.0001)+0 if False else x for x in range(int(c)-1,int(c)+2) if abs(x/ntarget - v) <= 0.0051})
    need = N-ntarget
    use = [j for j in range(15) if not (NOP1 and j % 3 == 0)]
    # DFS: need개를 빼서 tot - sum in tgt_sets
    sols = []
    def ok_partial(cur):
        return all(cur[j] >= min(tgt_sets[j]) for j in use)
    def dfs(start, chosen, cur):
        if len(sols) > 2000: return
        if len(chosen)==need:
            if all(cur[j] in tgt_sets[j] for j in use): sols.append(tuple(chosen))
            return
        for t in range(start, N):
            nc = [cur[j]-V[t][j] for j in range(15)]
            if all(nc[j] >= min(tgt_sets[j]) for j in use):
                chosen.append(t); dfs(t+1, chosen, nc); chosen.pop()
    dfs(0, [], tot)
    return tot, tgt_sets, sols
if __name__ == "__main__":
    kind, N, nt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    NOP1 = len(sys.argv) > 4 and sys.argv[4] == "nop1"
    tot, tg, sols = run(kind, N, nt)
    print("전체 56/98 기준 개수", tot)
    print("목표 집합", [sorted(s) for s in tg])
    print("해의 수", len(sols)); print(sols[:10])
