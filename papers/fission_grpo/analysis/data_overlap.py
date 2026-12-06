"""학습 데이터(공개 630개)와 BFCL v4 multi-turn 도구 이름·인자 이름의 겹침을 센다.
입력: repo/data/multi_turn_data_630_train.parquet, repo/bfcl_v4_benchmark/.../multi_turn_func_doc/*.json
출력: data_overlap_results.json (이 스크립트와 같은 폴더). repo/는 논문 폴더 안의 공식 저장소 clone(이 스크립트의 상위 폴더 아래).
실행: python3 -I analysis/data_overlap.py (pyarrow 필요)
"""
import json, re, sys, glob, os, collections
import pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
t = pq.read_table(os.path.join(ROOT, 'repo/data/multi_turn_data_630_train.parquet')).to_pylist()
doc_dir = os.path.join(ROOT, 'repo/bfcl_v4_benchmark/bfcl_eval/data/multi_turn_func_doc')
bfcl = {}  # backend -> {name: params}
for f in sorted(glob.glob(doc_dir + '/*.json')):
    be = os.path.basename(f)[:-5]
    bfcl[be] = {}
    for line in open(f):
        line = line.strip()
        if line:
            d = json.loads(line); bfcl[be][d['name']] = set(d['parameters']['properties'])
bfcl_names = {n for be in bfcl.values() for n in be}
tools_by_row = []; n_gt_calls = 0; gt_names = collections.Counter(); n_tools_listed = []
n_user_turns = []; src = collections.Counter(); sys_hash = collections.Counter()
for r in t:
    src[r['data_source']] += 1
    sysmsg = r['prompt'][0]['content']
    m = re.search(r'<tools>\s*(\[.*\])\s*</tools>', sysmsg, re.S)
    tl = json.loads(m.group(1)); tools_by_row.append({x['name']: set(x['parameters'].get('properties', {})) for x in tl})
    n_tools_listed.append(len(tl)); sys_hash[sysmsg] += 1
    n_user_turns.append(sum(1 for x in r['prompt'] if x['role'] == 'user'))
    gt = json.loads(r['reward_model']['ground_truth'])
    n_gt_calls += len(gt)
    for g in gt: gt_names[g['name']] += 1
train_names = {n for d in tools_by_row for n in d}
inter = train_names & bfcl_names
# 같은 이름 도구에서 인자 이름 집합이 일치하는 비율
same_args = 0; diff_args = []
for n in sorted(inter):
    tp = next(d[n] for d in tools_by_row if n in d)
    bp = next(be[n] for be in bfcl.values() if n in be)
    (same_args := same_args + 1) if tp == bp else diff_args.append((n, sorted(tp), sorted(bp)))
rows_with_overlap_gt = sum(1 for r in t if any(g['name'] in bfcl_names for g in json.loads(r['reward_model']['ground_truth'])))
rows_all_gt_overlap = sum(1 for r in t if all(g['name'] in bfcl_names for g in json.loads(r['reward_model']['ground_truth'])))
gt_calls_overlap = sum(c for n, c in gt_names.items() if n in bfcl_names)
per_be = {}
for be, d in bfcl.items():
    names = set(d)
    per_be[be] = {'bfcl_tools': len(names), 'in_train_tool_lists': len(names & train_names),
                  'gt_calls_on_these': sum(c for n, c in gt_names.items() if n in names)}
# 시스템 프롬프트(=도구 라이브러리)별: 행 수, 도구 수, BFCL 이름 도구 수, 어느 BFCL 백엔드인지
name2be = {n: be for be, d in bfcl.items() for n in d}
libs = collections.OrderedDict()
for r, tb in zip(t, tools_by_row):
    key = r['prompt'][0]['content']
    g = libs.setdefault(key, {'rows': 0, 'tools': sorted(tb), 'gt': 0, 'gt_bfcl_named': 0})
    g['rows'] += 1
    for c in json.loads(r['reward_model']['ground_truth']):
        g['gt'] += 1; g['gt_bfcl_named'] += c['name'] in name2be
lib_rows = []
for i, g in enumerate(libs.values()):
    bec = collections.Counter(name2be[n] for n in g['tools'] if n in name2be)
    lib_rows.append({'lib': i, 'rows': g['rows'], 'n_tools': len(g['tools']), 'bfcl_named_tools': sum(bec.values()),
                     'bfcl_backend': (bec.most_common(1)[0][0] if bec else None), 'gt_calls': g['gt'], 'gt_calls_bfcl_named': g['gt_bfcl_named'],
                     'first_tools': g['tools'][:3]})
rows_in_bfcl_libs = sum(x['rows'] for x in lib_rows if x['bfcl_backend'])
res = {
 'libraries': lib_rows, 'n_libraries_with_bfcl_backend': sum(1 for x in lib_rows if x['bfcl_backend']), 'rows_in_bfcl_backed_libraries': rows_in_bfcl_libs,
 'per_backend': per_be,
 'n_rows': len(t), 'data_source': dict(src), 'distinct_system_prompts': len(sys_hash),
 'tools_listed_per_row_min_med_max': [min(n_tools_listed), sorted(n_tools_listed)[len(t)//2], max(n_tools_listed)],
 'user_turns_per_row_min_med_max': [min(n_user_turns), sorted(n_user_turns)[len(t)//2], max(n_user_turns)],
 'train_tool_names': len(train_names), 'bfcl_tool_names': len(bfcl_names),
 'bfcl_backends': {k: len(v) for k, v in bfcl.items()},
 'overlap_names': sorted(inter), 'n_overlap_names': len(inter),
 'overlap_with_identical_arg_names': same_args, 'overlap_with_different_arg_names': len(diff_args),
 'diff_args_examples': diff_args[:8],
 'gt_calls_total': n_gt_calls, 'gt_calls_on_overlap_names': gt_calls_overlap,
 'rows_with_any_gt_overlap': rows_with_overlap_gt, 'rows_all_gt_overlap': rows_all_gt_overlap,
 'gt_top_names': gt_names.most_common(15),
 'train_only_names_examples': sorted(train_names - bfcl_names)[:30],
}
json.dump(res, open(os.path.join(HERE, 'data_overlap_results.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('diff_args_examples',)}, ensure_ascii=False, indent=1))
