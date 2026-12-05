"""표 10·11 재계산: 공개 JSONL의 태그를 표 12 영문 유형으로 옮겨 세고 논문 값과 비교. 모델 호출 없음.
Handle_Error(异常应对错误)는 표 12에 없으므로 Null/Timeout 합계(429)와 맞는지만 본다."""
import json, collections, os
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ld = lambda p: [json.loads(l) for l in open(os.path.join(base,p),encoding='utf-8') if l.strip()]
L1a=ld('data/LEVEL-1/LEVEL-1_augmented.jsonl'); L1r=ld('data/LEVEL-1/LEVEL-1_real_rollout.jsonl')
L2a=ld('data/LEVEL-2/LEVEL-2_augmented.jsonl'); L2r=ld('data/LEVEL-2/LEVEL-2_real_rollout.jsonl')
ZH={'参数类型错误':'Type_Error','参数名称错误':'Parameter_Error','参数值非法':'Parameter_Invalid','必要参数缺失':'Parameter_Missing',
 '必要工具缺失':'Toolcall_Missing','工具调用冗余':'Toolcall_Redundancy','异常应对错误':'Handle_Error','工具名称错误':'Tool_name_Error',
 '工具选择错误':'Tool_select_Error','错误串行':'Serial_Error','错误并行':'Parallelism_Error','依赖关系错误':'Dependence_Error','依赖关系缺失':'Dependence_Null'}
en=lambda t: ZH.get(t,t)
T10={'Parameter_Missing':333,'Parameter_Invalid':341,'Parameter_Error':276,'Type_Error':322,'Tool_name_Error':258,'Tool_select_Error':266,'Toolcall_Missing':307,'Toolcall_Redundancy':296,'Dependence_Error':278,'Dependence_Null':252,'Serial_Error':407,'Parallelism_Error':268,'Null_Error':210,'Timeout_Error':219}
T11={'Parameter_Missing':(429,443,198),'Parameter_Invalid':(528,544,204),'Parameter_Error':(428,416,187),'Type_Error':(598,553,197),'Tool_name_Error':(554,485,181),'Tool_select_Error':(435,370,177),'Toolcall_Missing':(558,554,203),'Toolcall_Redundancy':(540,530,206),'Dependence_Error':(449,483,208),'Dependence_Null':(395,417,203),'Serial_Error':(506,494,191),'Parallelism_Error':(353,397,214),'Null_Error':(394,456,189),'Timeout_Error':(426,451,191)}
C=collections.Counter
res={}
l1=C(r['tag'] for r in L1a)+C(en(r['tag']) for r in L1r)
rows=[]
for k,v in T10.items():
    if k in('Null_Error','Timeout_Error'): continue
    rows.append((k,v,l1[k]))
nt=(T10['Null_Error']+T10['Timeout_Error'], l1['Null_Error']+l1['Timeout_Error']+l1['Handle_Error'])
res['T10']={'rows(type,paper,data)':rows,'Null+Timeout(paper,data aug+Handle)':nt,'Handle_Error_real':l1['Handle_Error'],
  'Null_aug':l1['Null_Error'],'Timeout_aug':l1['Timeout_Error'],'paper_Null_minus_aug':T10['Null_Error']-l1['Null_Error'],'paper_Timeout_minus_aug':T10['Timeout_Error']-l1['Timeout_Error']}
res['T10']['all_match_except_nulltimeout_split']=all(a==b for _,a,b in rows) and nt[0]==nt[1]
l2=[]
for i in (1,2,3):
    c=C(r.get(f'tag_{i}') for r in L2a)+C(en(r.get(f'tag_{i}')) for r in L2r)
    l2.append(c)
t11=[]
for k,v in T11.items():
    if k in('Null_Error','Timeout_Error'): continue
    t11.append((k,v,tuple(l2[i][k] for i in range(3))))
nt11=[(T11['Null_Error'][i]+T11['Timeout_Error'][i], l2[i]['Null_Error']+l2[i]['Timeout_Error']+l2[i]['Handle_Error']) for i in range(3)]
res['T11']={'rows(type,paper(R1,R2,R3),data(R1,R2,R3))':t11,'Null+Timeout per round (paper,data)':nt11}
valid=lambda c:{k:v for k,v in c.items() if k not in(None,'') }
res['T11']['data_round_totals']=[sum(valid(c).values()) for c in l2]
res['T11']['paper_round_totals']=[sum(v[i] for v in T11.values()) for i in range(3)]
res['T11']['rows_mismatch']=[(k,p,d) for k,p,d in t11 if tuple(p)!=tuple(d)]
res['T11']['None_or_empty_tag2_real']=sum(1 for r in L2r if r.get('tag_2') in (None,'None',''))
# 오류가 라운드 몇 개인가(LEVEL-2 각 인스턴스에서 비어 있지 않은 태그 수)
def nt_(r): return sum(1 for i in(1,2,3) if r.get(f'tag_{i}') not in(None,'None',''))
res['L2_n_tags_aug']=dict(C(nt_(r) for r in L2a)); res['L2_n_tags_real']=dict(C(nt_(r) for r in L2r))
# raw tag_2 None 표기
res['raw_tag2_values_real_None_types']=dict(C(repr(r.get('tag_2')) for r in L2r if r.get('tag_2') in(None,'None','')))
res['L1_real_ids']=(L1r[0]['id'],L1r[-1]['id']); res['L2_real_ids']=(L2r[0]['id'],L2r[-1]['id'])
res['unique_query_id']={'L1a':len({r['query_id'] for r in L1a}),'L1r':len({r['query_id'] for r in L1r}),'L2a':len({r['query_id'] for r in L2a}),'L2r':len({r['query_id'] for r in L2r}),
   'all':len({r['query_id'] for r in L1a+L1r+L2a+L2r})}
res['query_overlap_L1_L2']=len({r['query_id'] for r in L1a+L1r}&{r['query_id'] for r in L2a+L2r})
json.dump(res,open(os.path.join(base,'analysis','recount_tables_results.json'),'w'),ensure_ascii=False,indent=1,default=list)
print(json.dumps(res,ensure_ascii=False,indent=1,default=list))
