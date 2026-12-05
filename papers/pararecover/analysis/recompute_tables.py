"""논문 표 2–8 인쇄값 재계산(내부 일관성, 모델 수준 상관, 구별 가능성 민감도). 모델 호출 없음, 표준 라이브러리만."""
import json, math, os, itertools, statistics as st
base=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
# ---- Table 2 (SI, DR, ES, Avg, Pass@1) L1 / L2
T2={
'GPT-4o':((56.08,59.10,39.16,51.45,92.21),(47.90,53.73,32.59,44.74,91.50)),
'GPT-4o mini':((49.91,46.20,29.83,41.98,89.32),(44.85,40.41,25.45,36.90,88.84)),
'GPT-5 nano':((43.88,55.31,25.07,41.42,89.50),(40.53,51.61,22.56,38.23,88.92)),
'GPT-5.2':((57.51,81.81,41.21,60.24,92.61),(55.24,80.75,41.61,59.20,91.84)),
'Claude Sonnet 4.6':((69.12,74.36,50.27,64.58,94.10),(65.84,71.22,48.63,61.90,93.50)),
'Claude Opus 4.6':((73.56,78.94,55.18,69.23,94.78),(70.38,76.41,53.76,66.85,94.05)),
'Gemini 3.1 flash':((68.35,65.87,47.19,60.47,93.82),(63.50,61.13,45.04,56.56,93.25)),
'Gemini 3.1 pro':((66.90,61.72,48.23,58.95,93.68),(63.22,62.08,47.18,57.49,93.22)),
'Qwen 3 8B':((47.61,57.08,25.72,43.47,91.84),(45.41,51.12,26.69,41.07,91.37)),
'Qwen 3 32B':((52.26,56.94,31.17,46.80,92.08),(50.42,54.55,31.94,45.64,91.86)),
'Qwen 3.5 9B':((56.58,72.78,38.35,55.90,92.21),(53.12,68.65,37.27,52.98,92.14)),
'Qwen 3.5 122B-A10B':((72.48,77.87,52.28,67.54,94.50),(69.12,74.77,51.34,65.08,93.04)),
'GLM 4.5 Air':((62.46,61.03,42.62,55.37,93.50),(58.43,59.33,41.67,53.14,92.72)),
'GLM 4.6':((66.20,55.91,47.80,56.64,93.81),(63.42,52.68,48.47,54.86,93.06)),
'DeepSeek-V4-flash':((73.74,75.80,54.57,68.04,94.13),(71.04,73.82,54.23,66.36,93.17)),
'DeepSeek-V4-flash*':((74.23,74.53,56.49,68.42,94.67),(71.50,72.90,55.30,66.57,93.86)),
'DeepSeek-V4-pro':((74.30,72.35,58.21,68.29,94.13),(71.47,71.10,57.03,66.50,93.01)),
}
R={}
R['T2_raw']={m:{'L1(SI,DR,ES,Avg,Pass@1)':a,'L2(SI,DR,ES,Avg,Pass@1)':b} for m,(a,b) in T2.items()}
# (a) Avg = mean(SI,DR,ES)?
bad=[]
for m,(a,b) in T2.items():
    for lv,x in(('L1',a),('L2',b)):
        calc=round((x[0]+x[1]+x[2])/3,2)
        if abs(calc-x[3])>0.011: bad.append((m,lv,x[3],calc))
R['T2_avg_mismatch(>0.011)']=bad
# (b) 모델 수준 상관: DR vs ES, SI vs ES, Pass@1 vs ES
def rank(v):
    s=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and v[s[j+1]]==v[s[i]]: j+=1
        for k in range(i,j+1): r[s[k]]=(i+j)/2+1
        i=j+1
    return r
def pear(x,y):
    mx,my=st.mean(x),st.mean(y); sx=math.sqrt(sum((a-mx)**2 for a in x)); sy=math.sqrt(sum((b-my)**2 for b in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/(sx*sy)
def fz(r,n):
    z=math.atanh(r); se=1/math.sqrt(n-3); return (math.tanh(z-1.96*se),math.tanh(z+1.96*se))
names=list(T2)
cor={}
for li,lv in enumerate(('L1','L2')):
    col=lambda k:[T2[m][li][k] for m in names]
    for a,b,k1,k2 in(('DR','ES',1,2),('SI','ES',0,2),('SI','DR',0,1),('Pass@1','ES',4,2),('Pass@1','DR',4,1)):
        x,y=col(k1),col(k2); r=pear(x,y); rs=pear(rank(x),rank(y)); lo,hi=fz(r,len(x))
        cor[f'{lv} {a}-{b}']={'pearson':round(r,3),'ci95_fisher':(round(lo,3),round(hi,3)),'spearman':round(rs,3),'n_models':len(x)}
R['model_level_corr']=cor
# DR와 ES 순위 차: DR 순위 vs ES 순위가 가장 어긋나는 모델
for li,lv in enumerate(('L1','L2')):
    dr=rank([-T2[m][li][1] for m in names]); es=rank([-T2[m][li][2] for m in names])
    R[f'{lv}_DR_rank_minus_ES_rank']={m:(int(d),int(e)) for m,d,e in zip(names,dr,es) if abs(d-e)>=6}
# Pass@1 범위 vs ES 범위
R['range']={lv:{'pass1':(min(T2[m][i][4] for m in names),max(T2[m][i][4] for m in names)),'ES':(min(T2[m][i][2] for m in names),max(T2[m][i][2] for m in names)),
   'DR':(min(T2[m][i][1] for m in names),max(T2[m][i][1] for m in names))} for i,lv in enumerate(('L1','L2'))}
# (c) 인접 순위 격차와 구별에 필요한 표본(가정 기반)
adj={}
for li,lv in enumerate(('L1','L2')):
    order=sorted(names,key=lambda m:-T2[m][li][3]); gaps=[(order[i],order[i+1],round(T2[order[i]][li][3]-T2[order[i+1]][li][3],2)) for i in range(len(order)-1)]
    adj[lv]=gaps
R['adjacent_avg_gaps']=adj
def z_two(alpha):
    # 역정규 근사(이분법)
    lo,hi=0,10
    for _ in range(80):
        mid=(lo+hi)/2; p=2*(1-0.5*(1+math.erf(mid/math.sqrt(2))))
        if p>alpha: lo=mid
        else: hi=mid
    return (lo+hi)/2
zH=z_two(0.05/16)  # 인접 16쌍 Holm 최악(가장 작은 p 기준) 보수적 임계
sens={}
for sd in(10,15,20):  # 쌍별 차이의 표준편차(점수 0-100, 가정)
    for n in(400,1000,4033):
        sens[f'paired_sd={sd},n={n}']=round(zH*sd/math.sqrt(n),2)
R['holm_z']=round(zH,3); R['min_detectable_gap_points(Holm 16 pairs, assumed paired SD, n=instances)']=sens
# 군집 보정: 증강 인스턴스는 쿼리 ~400개에서 나옴 -> 쿼리 단위 군집이 유효 n
R['note_cluster']='LEVEL-1 증강 2,612행은 고유 쿼리 191개, LEVEL-2 증강 5,202행은 212개 (analysis/difficulty_stats_results.json). 쿼리 단위 군집 부트스트랩이 맞음'
# (d) 표 3/4 화살표와 가중 평균
T3={ # GPT-4o-mini: type: (L1 DR,SI,ES, L2 DR,SI,ES)
'Dependence_Error':(34.89,46.89,25.22,33.71,43.80,24.85),'Dependence_Null':(39.34,48.15,22.20,34.61,44.07,23.05),'Parallelism_Error':(34.19,54.26,29.79,32.53,47.48,26.83),'Serial_Error':(41.26,49.78,26.24,33.99,48.09,26.26),
'Parameter_Error':(57.35,51.95,32.80,48.82,44.88,27.05),'Parameter_Invalid':(49.63,49.21,29.95,45.67,44.82,28.51),'Parameter_Missing':(57.93,49.63,31.90,48.53,45.86,29.81),'Type_Error':(55.19,49.04,31.56,46.68,47.71,31.18),
'Null_Error':(46.12,44.48,23.88,37.74,37.20,17.14),'Timeout_Error':(44.17,41.98,21.57,37.28,37.27,16.39),'Tool_name_Error':(41.91,35.03,16.80,35.61,34.99,17.72),'Tool_select_Error':(42.07,52.66,28.98,40.38,44.64,22.64),
'Toolcall_Missing':(35.81,54.35,26.65,37.11,32.36,16.91),'Toolcall_Redundancy':(31.85,52.01,27.06,27.99,29.79,18.36)}
T4={
'Dependence_Error':(72.56,79.22,53.37,71.71,73.45,52.23),'Dependence_Null':(74.02,76.09,50.87,72.75,70.88,51.60),'Parallelism_Error':(71.12,81.06,56.12,69.46,73.14,55.44),'Serial_Error':(73.55,78.42,55.86,71.77,70.74,54.09),
'Parameter_Error':(84.32,67.11,54.39,80.47,70.08,55.50),'Parameter_Invalid':(79.74,72.11,54.21,79.03,72.26,56.82),'Parameter_Missing':(81.80,63.92,52.59,79.84,68.22,54.36),'Type_Error':(83.10,68.40,55.24,79.68,67.15,56.04),
'Null_Error':(73.13,72.24,54.81,70.77,70.71,51.21),'Timeout_Error':(71.51,68.07,53.21,70.74,71.57,52.50),'Tool_name_Error':(76.89,63.77,52.75,74.71,64.35,52.84),'Tool_select_Error':(75.85,81.70,56.01,73.80,72.21,53.74),
'Toolcall_Missing':(74.03,81.34,58.98,72.39,75.86,53.98),'Toolcall_Redundancy':(69.31,83.44,55.53,66.13,77.41,52.84)}
# 표 3/4의 열 순서는 (DR,SI,ES). 표 10 L1 가중치
W={'Parameter_Missing':333,'Parameter_Invalid':341,'Parameter_Error':276,'Type_Error':322,'Tool_name_Error':258,'Tool_select_Error':266,'Toolcall_Missing':307,'Toolcall_Redundancy':296,'Dependence_Error':278,'Dependence_Null':252,'Serial_Error':407,'Parallelism_Error':268,'Null_Error':210,'Timeout_Error':219}
def wmean(T,idx): 
    tw=sum(W.values()); return sum(T[k][idx]*W[k] for k in T)/tw
chk={}
for name,T,ref in(('GPT-4o mini',T3,T2['GPT-4o mini'][0]),('DeepSeek-V4-flash',T4,T2['DeepSeek-V4-flash'][0])):
    # T2 ref=(SI,DR,ES,...)
    chk[name]={'L1 weighted DR (T10 weights)':round(wmean(T,0),2),'T2 DR':ref[1],'L1 weighted SI':round(wmean(T,1),2),'T2 SI':ref[0],'L1 weighted ES':round(wmean(T,2),2),'T2 ES':ref[2]}
R['table3_4_weighted_vs_table2']=chk
# 화살표 재계산(L2 vs L1 상대 변화 %)
def arrows(T):
    bad=[]
    stated={'T3':None}
    out={}
    for k,v in T.items():
        out[k]=tuple(round((v[3+i]-v[i])/v[i]*100,1) for i in range(3))
    return out
R['T3_relchange_L2_vs_L1_pct(DR,SI,ES)']=arrows(T3)
# 병렬 특화 유형 vs 나머지 (표 10 가중)
par=['Dependence_Error','Dependence_Null','Parallelism_Error','Serial_Error']
def grp(T,idx,keys):
    w=sum(W[k] for k in keys); return round(sum(T[k][idx]*W[k] for k in keys)/w,2)
oth=[k for k in W if k not in par]
R['parallel_specific_vs_other_L1']={nm:{'DR':(grp(T,0,par),grp(T,0,oth)),'SI':(grp(T,1,par),grp(T,1,oth)),'ES':(grp(T,2,par),grp(T,2,oth))} for nm,T in(('GPT-4o-mini',T3),('DeepSeek-V4-flash',T4))}
# (e) 표 5
EMA=[0.8225,0.8125,0.8275,0.8250,0.8100,0.8125,0.8025,0.7950,0.7925,0.8275,0.7875,0.7875,0.7850]
MAE=[0.1062,0.1100,0.1100,0.1162,0.0950,0.1150,0.0988,0.1088,0.1338,0.1075,0.1425,0.1562,0.1700]
HM=[0.6363,0.5550,0.5725,0.5300,0.3250,0.4475,0.2350,0.4238,0.4963,0.5125,0.4750,0.4938,0.4538]
LM=[0.6700,0.5725,0.5775,0.5688,0.3950,0.4625,0.2463,0.3925,0.5100,0.5150,0.4725,0.4775,0.3963]
R['T5']={'mean_EMA':round(st.mean(EMA),4),'stated_EMA':0.8067,'mean_MAE':round(st.mean(MAE),4),'stated_MAE':0.1208,'mean_human':round(st.mean(HM),4),'stated_human':0.4736,'mean_llm':round(st.mean(LM),4),'stated_llm':0.4813,
 'dims':13,'n_per_dim':400}
def wilson(p,n,z=1.96):
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return (round(c-h,4),round(c+h,4))
R['T5']['wilson95_overall_EMA_n=400']=wilson(0.8067,400); R['T5']['wilson95_overall_EMA_n=5200(13x400, 문항 독립 가정)']=wilson(0.8067,5200)
R['T5']['per_dim_llm_minus_human']={d:round(l-h,4) for d,l,h in zip(['D1','D2','D3','D4','D5','E1','E2','E3','E4','S1','S2','S3','S4'],LM,HM)}
# 점수 3수준(0,0.5,1)에서 'MAE 0.12' 해석: 항상 대표값 예측(우연 수준) 대비
# (f) 표 6 judge 차이
T6={'GPT-4o':((51.45,52.31),(44.74,45.41)),'Claude Opus 4.6':((69.23,69.20),(66.85,67.24)),'Qwen3-8B':((43.47,43.76),(41.07,41.34)),'DeepSeek-V4-flash':((68.04,68.47),(66.36,67.67)),'DeepSeek-V4-pro':((68.29,68.87),(66.50,67.36))}
R['T6_gpt4o_minus_deepseek_judge']={m:(round(v[0][1]-v[0][0],2),round(v[1][1]-v[1][0],2)) for m,v in T6.items()}
for li,lv in enumerate(('L1','L2')):
    for ji,jn in enumerate(('DS_judge','GPT4o_judge')):
        R[f'T6_rank_{lv}_{jn}']=sorted(T6,key=lambda m:-T6[m][li][ji])
# (g) 표 7/8
T7={'Base':((47.35,57.75,26.48,43.86),(46.33,51.06,27.72,41.70)),'Few-shot':((48.75,57.82,26.83,44.47),(47.62,51.20,27.91,42.24)),'SFT':((49.35,58.42,27.05,44.94),(48.53,51.73,27.85,42.70)),'DPO':((53.42,62.71,31.16,49.10),(53.02,55.27,30.95,46.41))}
R['T7_avg_check']={m:[(round(sum(x[:3])/3,2),x[3]) for x in v] for m,v in T7.items()}
R['T7_gain_vs_base']={m:(round(v[0][3]-T7['Base'][0][3],2),round(v[1][3]-T7['Base'][1][3],2)) for m,v in T7.items()}
R['T7_base_vs_T2_Qwen3_8B']={'T7 base L1/L2':(43.86,41.70),'T2 Qwen3-8B L1/L2':(43.47,41.07),'note':'다른 테스트 집합(표 7은 보류 테스트 집합)일 가능성. 크기 미기재'}
T8={'Base':((20.43,36.50,10.25,91.84),(17.07,30.21,13.22,91.37)),'SFT':((21.29,37.12,6.71,92.42),(18.42,31.64,9.41,92.02)),'DPO':((26.20,40.85,5.90,94.30),(21.31,33.10,9.08,93.97))}
R['T8_DPO_minus_base']={'L1':[round(a-b,2) for a,b in zip(T8['DPO'][0],T8['Base'][0])],'L2':[round(a-b,2) for a,b in zip(T8['DPO'][1],T8['Base'][1])],'cols':'ToolUseEff,E5,InvalidDAG,Pass@1'}
# 같은 모델 표 2 vs 표 8 Pass@1 일치
R['T2_Qwen3_8B_pass1_vs_T8_base']=(T2['Qwen 3 8B'][0][4],T2['Qwen 3 8B'][1][4],T8['Base'][0][3],T8['Base'][1][3])
# Pass@1 Wilson 민감도 (가정 n)
def pw(p,n): return wilson(p/100,n)
R['pass1_wilson_if_n']={f'n={n}':{'92.21':pw(92.21,n),'94.78':pw(94.78,n)} for n in(1000,4033,10626)}
json.dump(R,open(os.path.join(base,'analysis','recompute_tables_results.json'),'w'),ensure_ascii=False,indent=1,default=str)
for k,v in R.items(): print(k,'=',json.dumps(v,ensure_ascii=False,default=str)[:900])

# ---- 오류 유형(14칸) 수준 DR-ES 상관: 같은 모델 안에서 진단이 쉬운 유형이 복구도 좋은가
typ={}
for name,T in(('GPT-4o-mini',T3),('DeepSeek-V4-flash',T4)):
    for lv,off in(('L1',0),('L2',3)):
        ks=list(T); dr=[T[k][off] for k in ks]; si=[T[k][off+1] for k in ks]; es=[T[k][off+2] for k in ks]
        typ[f'{name} {lv}']={'DR-ES pearson':round(pear(dr,es),3),'DR-ES spearman':round(pear(rank(dr),rank(es)),3),'SI-ES pearson':round(pear(si,es),3),
           'DR range':(min(dr),max(dr)),'ES range':(min(es),max(es))}
R['type_level_corr_14_types']=typ
print('type_level_corr_14_types =',json.dumps(typ,ensure_ascii=False))

# ================= 전사 대조: paper/paper.txt 의 표 2, 3, 4를 기계적으로 읽어 위 입력과 비교 =================
import re
txt=open(os.path.join(base,'paper','paper.txt'),encoding='utf-8').read().splitlines()
num=r'(\d+\.\d+)'
def find_rows(start_pat,end_pat):
    s=next(i for i,l in enumerate(txt) if re.search(start_pat,l)); e=next(i for i,l in enumerate(txt) if i>s and re.search(end_pat,l))
    return txt[s:e]
V={}
# 표 2: 줄 안의 소수 10개(레벨1 5개 + 레벨2 5개)
t2=find_rows(r'Family\s+Model Name',r'Table 2: Performance')
got={}
for l in t2:
    vals=re.findall(r'\d+\.\d{2}\b',l)
    if len(vals)>=10:
        vals=vals[-10:]
        got[tuple(vals)]=l
t2_ok=0; t2_bad=[]
for m,(a,b) in T2.items():
    key=tuple(f'{x:.2f}' for x in a+b)
    if key in got: t2_ok+=1
    else: t2_bad.append(m)
V['T2_rows_matched_text']=t2_ok; V['T2_rows_not_found']=t2_bad
def parse34(start,end,T,name):
    lines=find_rows(start,end); ok=0; bad=[]; arrows={}
    for l in lines:
        mm=re.match(r'\s*([A-Za-z_\-]+)\s+(.*)$',l)
        if not mm or mm.group(1) not in T: continue
        k=mm.group(1); rest=mm.group(2)
        l1=re.findall(r'^\s*'+num+r'\s+'+num+r'\s+'+num,rest)
        l2=re.findall(num+r'\s*([↓↑])\s*'+num+'%',rest)
        if not l1 or len(l2)!=3: bad.append(k); continue
        v=tuple(float(x) for x in l1[0])+tuple(float(x[0]) for x in l2)
        if v==tuple(T[k]): ok+=1
        else: bad.append((k,v,T[k]))
        # 화살표: 표기 부호/크기 대 재계산
        for i,(val,ar,pct) in enumerate(l2):
            calc=(float(val)-T[k][i])/T[k][i]*100
            stated=-float(pct) if ar=='↓' else float(pct)
            arrows[(k,'DR SI ES'.split()[i])]=(round(calc,2),stated)
    big=[(k,c,s) for k,(c,s) in arrows.items() if abs(c-s)>0.06]
    return {'rows_matched':ok,'rows_bad':bad,'n_arrows':len(arrows),'arrow_mismatch_gt0.06pp':big}
V['T3']=parse34(r'Table 3|Structural-related Errors',r'Table 3: Performance',T3,'T3') if False else None
# 표 3/4는 제목이 표 아래에 있으므로 표 위 범위를 직접 잡는다
def block(title_line):
    j=next(i for i,l in enumerate(txt) if l.strip().startswith(title_line)); i0=max(0,j-22); return txt[i0:j]
def parse_block(lines,T):
    ok=0; bad=[]; arrows={}
    for l in lines:
        mm=re.match(r'\s*([A-Za-z_\-]+)\s+(.*)$',l)
        if not mm or mm.group(1) not in T: continue
        k=mm.group(1); rest=mm.group(2)
        l1=re.findall(r'^\s*'+num+r'\s+'+num+r'\s+'+num,rest); l2=re.findall(num+r'\s*([↓↑])\s*'+num+'%',rest)
        if not l1 or len(l2)!=3: bad.append(k); continue
        v=tuple(float(x) for x in l1[0])+tuple(float(x[0]) for x in l2)
        if v==tuple(T[k]): ok+=1
        else: bad.append((k,v,T[k]))
        for i,(val,ar,pct) in enumerate(l2):
            calc=(float(val)-T[k][i])/T[k][i]*100; stated=-float(pct) if ar=='↓' else float(pct)
            arrows[(k,'DR SI ES'.split()[i])]=(round(calc,2),stated)
    big=[(k,c,s) for k,(c,s) in arrows.items() if abs(c-s)>0.06]
    return {'rows_matched':ok,'rows_bad':bad,'n_arrows':len(arrows),'arrow_mismatch_gt0.06pp':big}
V['T3']=parse_block(block('Table 3: Performance'),T3); V['T4']=parse_block(block('Table 4: Performance'),T4)
R['transcription_check']=V
json.dump(R,open(os.path.join(base,'analysis','recompute_tables_results.json'),'w'),ensure_ascii=False,indent=1,default=str)
print('transcription_check =',json.dumps(V,ensure_ascii=False,default=str))
