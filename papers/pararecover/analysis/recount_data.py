"""공개 데이터(gbw206/ParaRecover)의 과제 수·오류 유형 분포를 다시 세어 논문 표 10·11과 대조한다.
실행: python3 -I analysis/recount_data.py  (data/ 가 있어야 함, 모델 호출 없음)"""
import json, collections, os, sys
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
def load(p):
    return [json.loads(l) for l in open(os.path.join(base, p), encoding='utf-8') if l.strip()]
F = {'L1a':'data/LEVEL-1/LEVEL-1_augmented.jsonl','L1r':'data/LEVEL-1/LEVEL-1_real_rollout.jsonl',
     'L2a':'data/LEVEL-2/LEVEL-2_augmented.jsonl','L2r':'data/LEVEL-2/LEVEL-2_real_rollout.jsonl'}
D = {k: load(v) for k, v in F.items()}
out = {'n_rows': {k: len(v) for k, v in D.items()}}
# 논문 표 10 (LEVEL-1), 표 11 (LEVEL-2 Round1/2/3)
T10 = {'Parameter_Missing':333,'Parameter_Invalid':341,'Parameter_Error':276,'Type_Error':322,'Tool_name_Error':258,
 'Tool_select_Error':266,'Toolcall_Missing':307,'Toolcall_Redundancy':296,'Dependence_Error':278,'Dependence_Null':252,
 'Serial_Error':407,'Parallelism_Error':268,'Null_Error':210,'Timeout_Error':219}
T11 = {'Parameter_Missing':(429,443,198),'Parameter_Invalid':(528,544,204),'Parameter_Error':(428,416,187),'Type_Error':(598,553,197),
 'Tool_name_Error':(554,485,181),'Tool_select_Error':(435,370,177),'Toolcall_Missing':(558,554,203),'Toolcall_Redundancy':(540,530,206),
 'Dependence_Error':(449,483,208),'Dependence_Null':(395,417,203),'Serial_Error':(506,494,191),'Parallelism_Error':(353,397,214),
 'Null_Error':(394,456,189),'Timeout_Error':(426,451,191)}
out['paper_T10_sum']=sum(T10.values()); out['paper_T11_sum']=[sum(v[i] for v in T11.values()) for i in range(3)]
c = collections.Counter
out['L1a_tag']=c(r['tag'] for r in D['L1a']); out['L1r_tag']=c(r['tag'] for r in D['L1r'])
for r in ('a','r'):
    for i in (1,2,3):
        out[f'L2{r}_tag_{i}']=c(x.get(f'tag_{i}') for x in D['L2'+r])
json.dump({k:(dict(v) if isinstance(v,collections.Counter) else v) for k,v in out.items()},
          open(os.path.join(base,'analysis','recount_data_results.json'),'w'),ensure_ascii=False,indent=1)
for k,v in out.items(): print(k, dict(v) if isinstance(v,collections.Counter) else v)
