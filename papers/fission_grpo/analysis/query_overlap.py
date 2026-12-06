"""학습 질의(공개 630개)의 사용자 발화가 BFCL v4 multi-turn 시험 문항(800개) 발화와 겹치는지 본다.
정확 일치와 단어 8-gram 겹침(Jaccard 최대)을 센다. 도구 이름 겹침은 data_overlap.py."""
import json, re, os, glob
import pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
norm = lambda s: re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', s.lower())).strip()
def grams(s, n=8):
    w = norm(s).split(); return {' '.join(w[i:i+n]) for i in range(max(0, len(w)-n+1))}
train = []
for r in pq.read_table(os.path.join(ROOT, 'repo/data/multi_turn_data_630_train.parquet')).to_pylist():
    for m in r['prompt']:
        if m['role'] == 'user': train.append(m['content'])
test = []; per_cat = {}
for f in sorted(glob.glob(os.path.join(ROOT, 'repo/bfcl_v4_benchmark/bfcl_eval/data/BFCL_v4_multi_turn_*.json'))):
    cat = os.path.basename(f)[len('BFCL_v4_multi_turn_'):-5]; n = 0
    for line in open(f):
        if not line.strip(): continue
        d = json.loads(line); n += 1
        for turn in d['question']:
            for m in turn:
                if m['role'] == 'user': test.append(m['content'])
    per_cat[cat] = n
tn = {norm(x) for x in test}
exact = sum(1 for x in train if norm(x) in tn)
tg = [grams(x) for x in test]; tg_all = set().union(*tg)
overl = sum(1 for x in train if grams(x) & tg_all)
best = 0
for x in train:
    g = grams(x)
    if not g: continue
    for h in tg:
        if h:
            j = len(g & h) / len(g | h); best = max(best, j)
res = {'train_user_turns': len(train), 'bfcl_user_turns': len(test), 'bfcl_tasks_per_category': per_cat,
       'exact_match_train_turns': exact, 'train_turns_sharing_8gram': overl, 'max_8gram_jaccard': round(best, 3)}
json.dump(res, open(os.path.join(HERE, 'query_overlap_results.json'), 'w'), indent=1); print(res)
