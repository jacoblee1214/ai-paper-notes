"""공개 JSONL의 호출 수·라운드 수·쿼리 재사용 통계. 모델 호출 없음."""
import json,collections,statistics as st,os
base=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
ld=lambda p:[json.loads(l) for l in open(os.path.join(base,p),encoding='utf-8') if l.strip()]
F={'L1a':'data/LEVEL-1/LEVEL-1_augmented.jsonl','L1r':'data/LEVEL-1/LEVEL-1_real_rollout.jsonl','L2a':'data/LEVEL-2/LEVEL-2_augmented.jsonl','L2r':'data/LEVEL-2/LEVEL-2_real_rollout.jsonl'}
D={k:ld(v) for k,v in F.items()}
def iv(x):
    try: return int(x)
    except: return None
out={}
for k,v in D.items():
    rg=[iv(r['round_gt']) for r in v]; fg=[iv(r['funcall_times_gt']) for r in v]
    pairs=[(a,b) for a,b in zip(rg,fg) if a is not None and b is not None]
    out[k]={'n':len(v),'missing_round_or_funcall':len(v)-len(pairs),'round_gt_mean':round(st.mean(a for a,_ in pairs),2),
      'funcall_gt_mean':round(st.mean(b for _,b in pairs),2),'frac_funcall_gt_round':round(sum(1 for a,b in pairs if b>a)/len(pairs),3),
      'unique_query_id':len({r['query_id'] for r in v}),'rows_per_query':round(len(v)/len({r['query_id'] for r in v}),2)}
for lv in('L1','L2'):
    vs=D[lv+'a']+D[lv+'r']
    pairs=[(iv(r['round_gt']),iv(r['funcall_times_gt'])) for r in vs]; pairs=[p for p in pairs if None not in p]
    out[lv]={'n':len(vs),'unique_query_id':len({r['query_id'] for r in vs}),'round_gt_mean':round(st.mean(a for a,_ in pairs),2),'funcall_gt_mean':round(st.mean(b for _,b in pairs),2)}
m1={r['query_id'] for r in D['L1a']+D['L1r']}; m2={r['query_id'] for r in D['L2a']+D['L2r']}
out['query_overlap_L1_L2']=len(m1&m2); out['unique_query_all']=len(m1|m2)
out['real_vs_aug_total']={'real':len(D['L1r'])+len(D['L2r']),'augmented':len(D['L1a'])+len(D['L2a'])}
out['fields']={k:sorted(v[0].keys()) for k,v in D.items()}
out['gold_fields_present']={'error_location_node':False,'gold_recovery_plan':False,'error_type_tag':True,'error_reason_free_text(real only)':True,'gt_rounds_and_calls':True}
json.dump(out,open(os.path.join(base,'analysis','difficulty_stats_results.json'),'w'),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1))

# ---- 증강 인스턴스의 군집 구조: (query, tag) 쌍이 몇 번 나오는가, 증강 쿼리 합집합
import collections as _c
x={}
pairs=_c.Counter((r['query_id'],r['tag']) for r in D['L1a'])
x['L1a_unique_query_tag_pairs']=len(pairs); x['L1a_max_dup']=max(pairs.values())
per_q=_c.Counter(r['query_id'] for r in D['L1a']); x['L1a_types_per_query_min_med_max']=(min(per_q.values()),sorted(per_q.values())[len(per_q)//2],max(per_q.values()))
aug_q=({r['query_id'] for r in D['L1a']}|{r['query_id'] for r in D['L2a']}); x['augmented_unique_queries_union']=len(aug_q)
real_q=({r['query_id'] for r in D['L1r']}|{r['query_id'] for r in D['L2r']}); x['real_unique_queries_union']=len(real_q); x['aug_real_query_overlap']=len(aug_q&real_q)
# 쿼리 군집 설계효과 근사: n=7814 행, 군집 크기 평균 m, ICC 가정 0.1/0.3 -> 유효 n
m=len(D['L1a']+D['L2a'])/len(aug_q)
x['aug_rows_per_union_query']=round(m,1)
x['effective_n_if_ICC']={str(icc):round(len(D['L1a']+D['L2a'])/(1+(m-1)*icc)) for icc in (0.1,0.3,0.5)}
json.dump({**json.load(open(os.path.join(base,'analysis','difficulty_stats_results.json'))),'cluster':x},open(os.path.join(base,'analysis','difficulty_stats_results.json'),'w'),ensure_ascii=False,indent=1)
print(json.dumps(x,ensure_ascii=False,indent=1))
