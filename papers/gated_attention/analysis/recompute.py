"""Gated Attention (arXiv:2505.06708) 표 재계산: 파라미터·FLOPs, 벤치마크 표본 오차, Table 5 산술.
numpy/stdlib만 사용. 실행: python3 analysis/recompute.py"""
import json, math, os
from statistics import NormalDist
Z = NormalDist()
out = {}

# ---------- 논문 표 값 (Table 1: 15A2B MoE, 400B 토큰) ----------
T1 = {  # 행: (이름, 추가 파라미터 M, PPL, Hellaswag, MMLU, GSM8k, C-eval)
 1:("Baseline",0,6.026,73.07,58.79,52.92,60.26), 2:("k=8",50,5.979,73.51,59.78,52.16,62.26),
 3:("q=48",201,5.953,73.59,58.45,53.30,59.67), 4:("+4 experts",400,5.964,73.19,58.84,52.54,63.19),
 5:("G1 elem sigmoid",201,5.761,74.64,60.82,55.27,62.20), 6:("G2 elem",25,5.820,74.38,59.17,53.97,61.00),
 7:("G3 elem",25,6.016,72.88,59.18,50.49,61.74), 8:("G4 elem",201,5.981,73.01,58.74,53.97,62.14),
 9:("G5 dense out",100,6.017,73.32,59.41,50.87,59.43), 10:("G1 headwise",1.6,5.792,74.50,60.05,54.44,62.61),
 11:("G2 headwise",0.2,5.808,74.38,59.32,53.53,62.61), 12:("G1 head-shared",201,5.801,74.34,60.06,53.15,61.01),
 13:("G2 head-shared",25,5.867,74.10,59.02,53.03,60.61), 14:("G1 additive SiLU",201,5.821,74.81,60.06,53.30,60.98),
 15:("G1 elem SiLU",201,5.822,74.22,60.49,54.59,62.34)}
# 벤치마크 문항 수(공개 표준 분할; 논문은 문항 수·분할을 적지 않음 -> 가정)
NQ = {"Hellaswag":10042,"MMLU":14042,"GSM8k":1319,"C-eval":1346,"HumanEval":164,"CMMLU":11582}

# ---------- 1. 파라미터 수 ----------
# MoE: 추가 파라미터 열에서 d_model, 층 수를 역산 (q=32,k=4,dk=128)
q,k,dk=32,4,128
cands=[]
for d in (1536,2048,2560,3072,4096):
    for L in range(16,49):
        g1=d*q*dk*L; g2=d*k*dk*L; g5=d*d*L; q48=2*d*16*dk*L; k8=2*d*4*dk*L
        if all(abs(a/1e6-b)<1.5 for a,b in [(g1,201),(g2,25),(g5,100),(q48,201),(k8,50)]):
            cands.append((d,L))
out["moe_inferred_dmodel_layers"]=cands
d,L=2048,24
add={"G1_elem":d*q*dk*L,"G1_head":d*q*L,"G2_elem":d*k*dk*L,"G2_head":d*k*L,"G5":d*d*L,"q48":2*d*16*dk*L,"k8":2*d*4*dk*L}
out["moe_added_params_M"]={a:round(b/1e6,2) for a,b in add.items()}
# 활성 파라미터 2.54B 대비 FLOPs 증가
act=2.54e9; ctx=4096
score_flops=L*4*(ctx/2)*q*dk   # 토큰당 QK^T와 AV, 인과 평균 길이 ctx/2 (순전파)
base=2*act+score_flops
out["moe_flops"]={"matmul_per_token_G":2*act/1e9,"score_per_token_G":score_flops/1e9,
  "G1_elem_extra_pct_of_matmul":100*add["G1_elem"]/act,
  "G1_elem_extra_pct_of_total":100*2*add["G1_elem"]/base,
  "G1_head_extra_pct_of_total":100*2*add["G1_head"]/base,
  "G1_elem_extra_pct_of_total_if_gate_params_in_2.54B":100*2*add["G1_elem"]/base}
# 비교: q=48 / +4 experts 가 추가 파라미터는 같거나 크지만 FLOPs 계산이 다름
# 밀집 1.7B (HF 공개 config): d=2048, L=28, q=16, kv=8, dk=128, vocab 152064, tie
def dense(dm=2048,Lh=28,qh=16,kvh=8,dkh=128,ff=6144,V=152064,gate=None):
    attn=dm*qh*dkh + 2*dm*kvh*dkh + qh*dkh*dm
    if gate=="elem": attn+=dm*qh*dkh
    if gate=="head": attn+=dm*qh
    mlp=3*dm*ff; norms=(2*dm+2*dkh)
    return Lh*(attn+mlp+norms)+V*dm+dm
b=dense(); e=dense(ff=5504,gate="elem"); h=dense(gate="head")
out["dense_params"]={"baseline":b,"elementwise_ff5504":e,"headwise_ff6144":h,
  "elem_minus_base":e-b,"head_minus_base":h-b,"elem_pct":100*(e-b)/b,"head_pct":100*(h-b)/b}
# FFN 폭을 5504로 줄이면 몇 파라미터가 맞는가
best=min(range(5000,6144),key=lambda f:abs(dense(ff=f,gate="elem")-b)); out["dense_ff_to_match_elementwise"]=best
out["dense_flops_G_per_token_matmul"]={"base":2*(b-152064*2048)/1e9,"elem":2*(e-152064*2048)/1e9}

# ---------- 2. 벤치마크 표본 오차와 z 검정 ----------
def p2z(a,b,n):
    pa,pb=a/100,b/100; se=math.sqrt(pa*(1-pa)/n+pb*(1-pb)/n)
    z=(pb-pa)/se; return se*100,z,2*(1-Z.cdf(abs(z)))
def holm(ps):
    idx=sorted(range(len(ps)),key=lambda i:ps[i]); adj=[0]*len(ps); run=0
    for r,i in enumerate(idx):
        run=max(run,min(1,(len(ps)-r)*ps[i])); adj[i]=run
    return adj
names=["Hellaswag","MMLU","GSM8k","C-eval"]
rows=[];ps=[]
for r in range(2,16):
    for j,nm in enumerate(names):
        a=T1[1][3+j]; b=T1[r][3+j]
        se,z,p=p2z(a,b,NQ[nm]); rows.append((r,nm,round(b-a,2),round(se,2),round(z,2),p)); ps.append(p)
adj=holm(ps)
out["table1_vs_baseline"]=[dict(row=r,bench=n,diff=d_,se=s,z=z,p=round(p,4),holm=round(a,4)) for (r,n,d_,s,z,p),a in zip(rows,adj)]
out["table1_sig_count_holm05"]=sum(a<0.05 for a in adj); out["table1_tests"]=len(adj)
# 쌍비교 (논문이 해석하는 차이)
pairs=[(5,10,"G1 elem vs headwise"),(5,6,"G1 elem vs G2 elem"),(5,15,"sigmoid vs SiLU"),(5,14,"mult vs additive"),(5,12,"head-specific vs shared"),(10,12,"headwise vs shared elem"),(3,5,"q=48 vs G1 (same +201M)")]
pr=[]
for a,b,lab in pairs:
    for j,nm in enumerate(names):
        se,z,p=p2z(T1[a][3+j],T1[b][3+j],NQ[nm]); pr.append(dict(pair=lab,bench=nm,diff=round(T1[b][3+j]-T1[a][3+j],2),z=round(z,2),p=round(p,3)))
out["table1_pairs"]=pr
# PPL: 4개 벤치 평균 Δ와 PPL 상관
import statistics
ppl=[T1[r][2] for r in range(1,16)]
avg=[statistics.mean(T1[r][3:7]) for r in range(1,16)]
mx,my=statistics.mean(ppl),statistics.mean(avg)
cov=sum((x-mx)*(y-my) for x,y in zip(ppl,avg)); out["ppl_vs_avgbench_corr"]=cov/math.sqrt(sum((x-mx)**2 for x in ppl)*sum((y-my)**2 for y in avg))
# 정수 환산 일관성 (표본 수 가정 점검)
def intcheck(vals,n): return [abs(v/100*n-round(v/100*n))<0.006*n/100*1 +0.02 for v in vals]
chk={}
for nm,col in [("GSM8k",5),("Hellaswag",3),("C-eval",6),("MMLU",4)]:
    vals=[T1[r][col] for r in T1]; hits=sum(abs(round(v/100*NQ[nm])/NQ[nm]*100-v)<0.0051 for v in vals); chk[nm]=f"{hits}/{len(vals)} 값이 k/{NQ[nm]}의 반올림과 일치"
he=[28.66,29.27,28.05,21.34,28.05,30.49,31.71,31.10,31.10,29.88,34.15,31.71,37.80]
chk["HumanEval(Table2)"]=f"{sum(abs(round(v/100*164)/164*100-v)<0.0051 for v in he)}/{len(he)} 값이 k/164와 일치"
out["integer_consistency"]=chk
# Table 2 쌍 (베이스라인 대 SDPA elementwise)
T2=[("1.7B 400B bs1024 28L","base",{"PPL":7.499,"HumanEval":28.66,"MMLU":50.21,"GSM8k":27.82,"Hellaswag":64.94,"C-eval":49.15,"CMMLU":49.52},"gate",{"PPL":7.404,"HumanEval":29.27,"MMLU":51.15,"GSM8k":28.28,"Hellaswag":65.48,"C-eval":50.72,"CMMLU":50.72}),
("1.7B 3.5T 28L","base",{"PPL":6.180,"HumanEval":34.15,"MMLU":59.10,"GSM8k":69.07,"Hellaswag":68.02,"C-eval":68.19,"CMMLU":64.95},"gate",{"PPL":6.130,"HumanEval":37.80,"MMLU":59.61,"GSM8k":70.20,"Hellaswag":68.84,"C-eval":68.52,"CMMLU":65.76}),
("1.7B 400B 48L lr4e-3","base",{"PPL":7.421,"HumanEval":28.05,"MMLU":52.04,"GSM8k":32.98,"Hellaswag":65.96,"C-eval":51.11,"CMMLU":51.86},"gate",{"PPL":7.288,"HumanEval":31.71,"MMLU":52.44,"GSM8k":32.37,"Hellaswag":66.28,"C-eval":52.06,"CMMLU":52.29}),
("1.7B 1T 48L lr5.3e-3","base",{"PPL":7.363,"HumanEval":29.88,"MMLU":54.44,"GSM8k":32.22,"Hellaswag":65.43,"C-eval":53.72,"CMMLU":53.37},"gate",{"PPL":7.101,"HumanEval":34.15,"MMLU":55.70,"GSM8k":36.69,"Hellaswag":67.17,"C-eval":54.51,"CMMLU":54.68})]
t2=[];p2=[]
for lab,_,bs,_,gs in T2:
    for nm in ["HumanEval","MMLU","GSM8k","Hellaswag","C-eval","CMMLU"]:
        se,z,p=p2z(bs[nm],gs[nm],NQ[nm]); t2.append(dict(setting=lab,bench=nm,diff=round(gs[nm]-bs[nm],2),z=round(z,2),p=round(p,3))); p2.append(p)
for t,a in zip(t2,holm(p2)): t["holm"]=round(a,3)
out["table2_gate_vs_base"]=t2
out["table2_sign_consistency"]={lab:sum(gs[n]>bs[n] for n in bs if n!="PPL") for lab,_,bs,_,gs in T2}
out["table2_ppl_delta"]={lab:round(gs["PPL"]-bs["PPL"],3) for lab,_,bs,_,gs in T2}

# ---------- 3. Table 5 (RULER) 산술 ----------
base_=[88.89,85.88,83.15,79.50]; gate_=[90.56,87.11,84.61,79.77]
yb=[82.90,71.52,61.23,37.94,37.51,31.65]; yg=[88.13,80.01,76.74,72.88,66.60,58.82]
out["ruler"]={"paren_base":[round(b-y,2) for b,y in zip(base_,yb)],"paren_gate":[round(b-y,2) for b,y in zip(gate_,yg)],
 "gate_minus_base_native":[round(g-b,2) for g,b in zip(gate_,base_)],"gate_minus_base_yarn":[round(g-b,2) for g,b in zip(yg,yb)]}
# RULER 점수 SE: 문항 수 비공개. 13개 과제 x 샘플 수 가정(과제당 500) 시 n=6500
for n in (1300,6500):
    pa=0.8; out.setdefault("ruler_se_pt_if_n",{})[n]=round(100*math.sqrt(2*.8*.2/n),2)

# ---------- 4. Table 4 점검 ----------
T4={"base":(1053,.467,6.026),"G1 elem":(94,.048,5.761),"G1 head":(98,.073,5.792),"G1 shared":(286,.301,5.801),"G2 v elem":(125,.297,5.820),"G1 input-indep":(471,.364,5.917),"G1 NS-sigmoid":(892,.451,5.900)}
# sink 이득(F-Attn 감소)과 PPL 이득의 관계: 순위가 일치하는가
ks=list(T4)[1:]
out["table4_rank"]={"by_Fattn":sorted(ks,key=lambda x:T4[x][1]),"by_PPL":sorted(ks,key=lambda x:T4[x][2]),"by_MAct":sorted(ks,key=lambda x:T4[x][0])}
# NS-sigmoid 평균 게이트 0.653 = 0.5+0.5*mean(sigmoid)=> 원래 평균 0.306
out["ns_sigmoid_implied_orig_mean"]=(0.653-0.5)/0.5
# 게이트 평균 0.116 -> SDPA 출력 평균 |.| 0.71 -> 0.05 (부록 A.2): 비율
out["abs_mean_ratio_after_before"]=0.05/0.71

# ---------- 5. sink/PPL 분해와 순위 상관 ----------
def rank(xs): 
    o=sorted(range(len(xs)),key=lambda i:xs[i]); r=[0]*len(xs)
    for k,i in enumerate(o): r[i]=k+1
    return r
allk=list(T4)
rf,rp=rank([T4[x][1] for x in allk]),rank([T4[x][2] for x in allk])
n_=len(allk); out["spearman_Fattn_vs_PPL_7rows"]=1-6*sum((a-b)**2 for a,b in zip(rf,rp))/(n_*(n_*n_-1))
rf2,rp2=rank([T4[x][1] for x in ks]),rank([T4[x][2] for x in ks]); n2=len(ks)
out["spearman_Fattn_vs_PPL_6gated"]=1-6*sum((a-b)**2 for a,b in zip(rf2,rp2))/(n2*(n2*n2-1))
out["ppl_gain_with_sink_intact"]={"NS-sigmoid(F-Attn .451)":round(6.026-5.900,3),"G2 v elem(F-Attn .297)":round(6.026-5.820,3),"G1 elem(F-Attn .048)":round(6.026-5.761,3)}
out["table1_ppl_gain_of_param_baselines"]={n:round(6.026-T1[r][2],3) for r,n in [(2,"k=8"),(3,"q=48"),(4,"+4 experts")]}
out["table1_top_gate_ppl_spread"]=round(max(T1[r][2] for r in (5,10,12,14,15,6,11))-T1[5][2],3)
import math as _m
out["sign_test_table2_23_of_24_p"]=2*sum(_m.comb(24,k) for k in (23,24))/2**24
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"recompute_results.json"),"w"),indent=1,ensure_ascii=False,default=str)
print(json.dumps({k:v for k,v in out.items() if k not in("table1_vs_baseline","table1_pairs","table2_gate_vs_base")},indent=1,ensure_ascii=False,default=str))
