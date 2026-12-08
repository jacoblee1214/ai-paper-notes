"""GSM-Symbolic 재평가(arXiv:2605.28700)의 인쇄된 표 재계산.
입력: 두 논문의 인쇄된 표(아래에 옮겨 적음). 모델 응답 파일은 공개되지 않아 문항 수준 재적합은 불가.
numpy/scipy만 사용. 실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json
"""
import json, math
import numpy as np
from scipy import stats
from scipy.special import expit

# ---- 원 논문 Table 1 (Mirzadeh et al., arXiv:2410.05229v2): GSM8K-100, Symbolic mean(SD), P1, P2, NoOp ----
# (name, gsm8k100, sym_mean, sym_sd, p1_mean, p1_sd, p2_mean, p2_sd, noop_mean, noop_sd)
ORIG = [
("Gemma2b",11.0,8.2,2.21,3.6,2.13,1.5,1.63,4.7,1.99),
("Gemma2b-it",11.0,8.2,2.21,1.5,1.49,1.5,1.63,4.1,2.48),
("Gemma-7b",50.0,25.6,3.25,26.0,5.30,3.1,1.92,8.7,2.71),
("Gemma-7b-it",33.0,25.6,3.25,6.0,3.38,3.1,1.92,8.7,2.71),
("Gemma2-2b",46.0,40.1,3.04,19.5,3.89,1.3,1.37,8.8,4.12),
("Gemma2-2b-it",46.0,40.1,3.04,19.5,3.89,4.5,1.94,15.7,3.97),
("Gemma2-9b",87.0,79.1,2.99,44.0,5.69,41.8,6.00,22.3,5.11),
("Gemma2-9b-it",87.0,79.1,2.99,68.1,4.77,41.8,6.00,22.3,5.11),
("Gemma2-27b-it",92.0,88.3,2.56,80.7,4.07,63.4,4.14,30.0,3.39),
("Phi-2",53.0,41.4,3.56,23.3,4.07,8.9,3.33,11.2,3.51),
("Phi-3-mini-128k",85.0,80.7,2.94,63.4,5.63,37.5,5.76,18.0,3.83),
("Phi-3-small-128k",89.0,83.7,2.65,72.0,3.65,50.7,4.99,24.5,4.81),
("Phi-3-medium-128k",89.0,82.5,2.86,75.8,3.89,53.1,4.80,29.4,4.18),
("Phi-3.5-mini",88.0,82.1,3.38,64.8,5.43,44.8,6.32,22.4,4.03),
("Mistral-7b-v0.1",48.0,41.1,3.36,17.4,4.82,5.5,2.55,16.2,4.43),
("Mistral-7b-inst-v0.1",42.0,30.5,3.47,13.1,3.51,4.0,2.24,10.1,3.42),
("Mistral-7b-v0.3",44.0,40.0,4.43,15.6,4.02,3.9,2.31,16.7,4.26),
("Mistral-7b-inst-v0.3",56.0,50.0,3.49,24.5,4.34,10.8,3.60,15.9,4.44),
("Mathstral-7b",80.0,74.0,3.49,57.4,5.20,35.5,5.07,20.4,3.58),
("Llama3-8b",61.0,74.6,2.94,53.8,4.54,12.3,3.43,18.6,3.86),
("Llama3-8b-inst",74.0,74.6,2.94,53.8,4.54,28.3,4.37,18.6,3.86),
("GPT-4o-mini",95.0,91.7,2.02,81.1,3.05,72.4,4.57,54.1,3.85),
("GPT-4o",95.0,94.9,1.87,93.9,2.59,88.0,3.43,63.1,4.53),
("o1-mini",93.0,94.5,1.58,94.3,2.57,89.1,3.56,66.0,4.60),
("o1-preview",96.0,92.7,1.82,95.4,1.72,94.0,2.38,77.4,3.84),
]
# 원 논문 Table 1에서 Symbolic 평균·SD가 짝(base/-it)과 완전히 같은 행
DUP = {"Gemma2b","Gemma2b-it","Gemma-7b","Gemma-7b-it","Gemma2-2b","Gemma2-2b-it","Gemma2-9b","Gemma2-9b-it","Llama3-8b","Llama3-8b-inst"}

# ---- 재평가 논문 Table 2/3/4 (arXiv:2605.28700, Anthology 판) ----
# (name, base, var, var_sd(Table4 'O'), delta, p_glmm, holm_p_printed, OR, ci_lo, ci_hi, ranef_var)
RE = [
("gemma-2b",19.0,12.0,2.67,-6.96,0.030,0.443,0.42,0.22,0.91,6.53),
("gemma-2b-it",10.0,7.5,2.09,-2.52,0.380,1.0,0.63,0.26,2.10,5.41),
("gemma-7b",48.0,47.7,3.49,-0.30,0.954,1.0,0.98,0.53,1.71,6.49),
("gemma-7b-it",31.0,22.8,2.74,-8.22,0.043,0.588,0.50,0.25,0.97,5.00),
("gemma-2-2b",24.0,20.9,3.13,-3.12,0.321,1.0,0.73,0.39,1.41,7.22),
("gemma-2-2b-it",42.0,41.8,3.11,-0.18,0.993,1.0,0.99,0.52,1.86,9.68),
("gemma-2-9b",69.0,61.1,3.36,-7.88,0.024,0.432,0.43,0.17,0.92,10.20),
("gemma-2-9b-it",86.0,82.6,3.00,-3.40,0.227,1.0,0.60,0.18,1.31,11.05),
("gemma-2-27b-it",90.0,87.6,1.92,-2.40,0.378,1.0,0.58,0.14,1.81,17.39),
("phi-2",60.0,39.7,3.39,-20.26,0.0005,0.0005,0.23,0.13,0.39,6.14),
("Phi-3-mini-128k",80.0,78.7,2.88,-1.30,0.710,1.0,0.85,0.38,1.76,8.95),
("Phi-3-medium-128k",91.0,88.2,2.57,-2.78,0.304,1.0,0.56,0.13,1.56,9.50),
("Phi-3.5-mini",87.0,79.4,2.43,-7.58,0.013,0.250,0.33,0.11,0.79,8.49),
("Mistral-7B-v0.1",38.0,33.0,3.28,-5.00,0.190,1.0,0.67,0.37,1.18,6.80),
("Mistral-7B-Inst-v0.1",36.0,27.5,3.92,-8.54,0.025,0.432,0.50,0.28,0.91,5.06),
("Mistral-7B-v0.3",33.0,35.5,3.04,2.50,0.511,1.0,1.25,0.64,2.43,7.08),
("Mistral-7B-Inst-v0.3",52.0,45.3,3.68,-6.68,0.072,0.864,0.60,0.34,1.04,6.98),
("Mathstral-7B",82.0,75.1,3.17,-6.88,0.042,0.588,0.47,0.19,0.96,6.46),
("Meta-Llama-3-8B",55.0,47.4,3.20,-7.56,0.026,0.432,0.49,0.25,0.91,11.25),
("Meta-Llama-3-8B-Inst",77.0,69.9,3.28,-7.08,0.078,0.864,0.48,0.21,1.07,9.95),
]
# 재평가 Table 15 'GSM' 열: γ 보정 후 변이 효과 OR (8개 모델) 와 Table 3의 원 OR
GAMMA = {"gemma-2b":(0.42,0.49),"Phi-3.5-mini":(0.33,0.59),"gemma-2-9b":(0.43,0.40),"Mathstral-7B":(0.47,0.49),
         "Meta-Llama-3-8B":(0.49,0.45),"gemma-7b-it":(0.50,0.58),"Mistral-7B-Inst-v0.1":(0.50,0.66),"phi-2":(0.23,0.31)}

def holm(p):
    p=np.asarray(p,float); m=len(p); o=np.argsort(p); adj=np.empty(m); run=0
    for k,i in enumerate(o):
        run=max(run,(m-k)*p[i]); adj[i]=min(1,run)
    return adj

def ztest_set(delta, sd):
    """기준 100문항의 단일 표본 잡음 SD = 50개 세트 정확도의 SD (귀무: 원문항이 템플릿의 교환 가능한 한 표본)."""
    z=np.asarray(delta)/np.asarray(sd); return z, 2*stats.norm.sf(np.abs(z))

out={}
# ===== A. 원 논문 주장 재계산 (Table 1, 25개 모델) =====
names=[r[0] for r in ORIG]
base=np.array([r[1] for r in ORIG]); sym=np.array([r[2] for r in ORIG]); sd=np.array([r[3] for r in ORIG])
d=base-sym; z,p=ztest_set(d,sd)
clean=np.array([n not in DUP for n in names])
def summ(mask):
    return dict(n=int(mask.sum()), n_base_gt_sym=int((d[mask]>0).sum()), n_z_gt_1=int((z[mask]>1).sum()),
                n_p05=int(((p<0.05)&(d>0))[mask].sum()), n_holm05=int((holm(p[mask])<0.05).sum()),
                mean_delta=float(d[mask].mean()), mean_sd=float(sd[mask].mean()),
                z_common=float(d[mask].mean()/sd[mask].mean()), z_stouffer=float(z[mask].sum()/math.sqrt(mask.sum())))
out["A_original_table1"]=dict(all25=summ(np.ones(25,bool)), clean15=summ(clean),
    per_model=[dict(model=n,delta=float(a),z=float(b),p=float(c),holm_p_all25=float(h)) for n,a,b,c,h in zip(names,d,z,p,holm(p))])
# P1,P2,NoOp: Symbolic -> 변형 하락의 z (두 SD의 제곱합, 독립 가정 = 보수적이지 않음 주의)
def drop_z(col_m, col_sd):
    m=np.array([r[col_m] for r in ORIG]); s=np.array([r[col_sd] for r in ORIG])
    dd=sym-m; zz=dd/np.sqrt(sd**2+s**2); return dd,zz
for lab,(cm,cs) in dict(P1=(4,5),P2=(6,7),NoOp=(8,9)).items():
    dd,zz=drop_z(cm,cs)
    out[f"A_{lab}"]=dict(n_z_gt_3=int((zz>3).sum()), n=25, min_drop=float(dd.min()), median_drop=float(np.median(dd)),
                         min_z=float(zz.min()), n_drop_gt0=int((dd>0).sum()))
    out[f"A_{lab}"]["clean15_n_z_gt_3"]=int((zz[clean]>3).sum())
# 이항 기대치: 100문항 세트 정확도의 SD vs sqrt(p(1-p)/100)
binom_sd=100*np.sqrt(sym/100*(1-sym/100)/100)
out["A_binomial_sd_ratio"]=dict(median_ratio=float(np.median((sd/binom_sd)[clean])),
    note="SD(세트 정확도)/이항 SD. 1보다 작음 = 템플릿이 고정되어 문항 간 난이도 분산이 빠지기 때문(과분산 아님)",
    per_model=[dict(model=n,sd=float(s),binom_sd=float(b),ratio=float(s/b)) for n,s,b in zip(names,sd,binom_sd)])

# ===== B. 재평가 논문: GLMM p 대 세트-SD z 검정, Holm =====
rn=[r[0] for r in RE]; rb=np.array([r[1] for r in RE]); rv=np.array([r[2] for r in RE]); rsd=np.array([r[3] for r in RE])
rd=rb-rv; rz,rp=ztest_set(rd,rsd); pg=np.array([r[5] for r in RE]); ph=np.array([r[6] for r in RE])
holm_re=holm(pg)
# 인쇄된 Holm 재현
out["B_holm_reproduce"]=dict(max_abs_diff_vs_printed=float(np.max(np.abs(holm_re-ph))), n_p05=int((pg<0.05).sum()),
    n_holm05=int((holm_re<0.05).sum()))
# 삽입 확인: 인쇄 p의 부호 있는 위치
sp=stats.spearmanr(rp,pg)
out["B_z_vs_glmm"]=dict(spearman_rho=float(sp.statistic), n_z_p05=int((rp<0.05).sum()), n_z_holm05=int((holm(rp)<0.05).sum()),
    per_model=[dict(model=n,delta=float(a),z=float(b),p_z=float(c),p_glmm=float(g),holm_glmm=float(h)) for n,a,b,c,g,h in zip(rn,rd,rz,rp,pg,holm_re)])
# 일관성: 20개 모델에서 하락 방향 수, 평균 하락, 상관 잡음 범위
neg=int((rd>0).sum())
out["B_pooled"]=dict(n_models=20, n_drop_direction=neg, sign_test_p_indep=float(2*stats.binom.sf(neg-1,20,0.5)),
    mean_delta_pp=float(rd.mean()), mean_sd=float(rsd.mean()),
    z_common_noise=float(rd.mean()/rsd.mean()), z_stouffer_indep=float(rz.sum()/math.sqrt(20)),
    note="기준 100문항이 모든 모델에 공통이므로 모델 간 기준 잡음은 상관됨. z_common = 완전 상관(최악), z_stouffer = 독립(최선)")
# 검정력: 모든 모델의 진짜 하락이 평균 Δ̄라면 유의 모델 수 기대값
for label,truth in [("uniform_mean_delta",np.full(20,rd.mean()))]:
    se=rsd
    pw=stats.norm.sf(1.96-truth/se)+stats.norm.cdf(-1.96-truth/se)
    zh=stats.norm.isf(0.05/2/20)  # 단순 Bonferroni 20
    pwb=stats.norm.sf(zh-truth/se)
    out["B_power"]=dict(assumed_true_drop_pp=float(rd.mean()), expected_n_sig_alpha05=float(pw.sum()), expected_n_sig_bonferroni20=float(pwb.sum()),
        observed_n_sig=int((pg<0.05).sum()), mde80_pp_alpha05=float(np.mean((1.96+0.8416)*rsd)),
        mde80_pp_bonf20=float(np.mean((zh+0.8416)*rsd)), mean_se_pp=float(rsd.mean()),
        p_ge8_under_null_indep=float(stats.binom.sf(7,20,0.05)))

# ---- arXiv v1·v2(Wald 단일 적합) Table 2 의 P 값. 'p<δ'(δ=0.001)는 0.0005로 둔다. gemma-2-2b는 적합이 비수렴 ----
WALD_V1 = [0.009,0.252,0.933,0.012,0.0005,0.956,0.012,0.210,0.286,0.0005,0.660,0.241,0.007,0.149,0.012,0.472,0.067,0.031,0.021,0.027]
wv=np.array(WALD_V1)
out["B_wald_v1"]=dict(n_p05=int((wv<0.05).sum()), n_holm05=int((holm(wv)<0.05).sum()),
    spearman_vs_boot=float(stats.spearmanr(wv,pg).statistic), spearman_vs_zset=float(stats.spearmanr(wv,rp).statistic),
    median_log10_ratio_boot_over_wald=float(np.median(np.log10(pg/wv))), median_log10_ratio_boot_over_zset=float(np.median(np.log10(pg/rp))),
    note="v1/v2는 Wald 단일 적합(유의 10/20), v3와 Anthology는 템플릿 군집 부트스트랩(유의 8/20)")

# ---- 템플릿 군집의 설계효과: 잠재 로지스틱 ICC = σ²/(σ²+π²/3), 변형 측 deff = 1+(50-1)·ICC ----
icc=np.array([r[10] for r in RE])/(np.array([r[10] for r in RE])+math.pi**2/3)
deff=1+49*icc
out["B_design_effect"]=dict(icc_median=float(np.median(icc)),icc_min=float(icc.min()),icc_max=float(icc.max()),
    deff_median=float(np.median(deff)),deff_min=float(deff.min()),deff_max=float(deff.max()),
    n_eff_variants_median=float(np.median(5000/deff)),
    note="변형 5,000문항의 유효 표본 수 ≈ 5000/deff (잠재 척도 ICC 근사). 템플릿 100개가 실질 독립 단위")
# 가우스-에르미트로 GLMM 함의 SD vs 관측 세트 SD
gh_x,gh_w=np.polynomial.hermite_e.hermegauss(80); gh_w=gh_w/gh_w.sum()
def implied_sd(p_target,s2):
    s=math.sqrt(s2); lo,hi=-12,12
    for _ in range(80):
        mid=(lo+hi)/2
        m=(gh_w*expit(mid+s*gh_x)).sum()
        if m<p_target: lo=mid
        else: hi=mid
    mu=(lo+hi)/2; q=expit(mu+s*gh_x)
    return mu, math.sqrt((gh_w*q*(1-q)).sum()/100)*100, math.sqrt((gh_w*q*(1-q)).sum())  # 100문항 세트 SD(pp), 문항 수준 SD
rows=[]
for n,v,s2,o in zip(rn,rv,[r[10] for r in RE],rsd):
    mu,sdp,_=implied_sd(v/100,s2)
    rows.append(dict(model=n,var_acc=float(v),ranef_var=float(s2),implied_set_sd_pp=float(sdp),observed_set_sd_pp=float(o),
                     ratio=float(o/sdp), binom_sd_pp=float(100*math.sqrt(v/100*(1-v/100)/100))))
rr=np.array([r["ratio"] for r in rows])
out["B_glmm_implied_sd"]=dict(median_ratio_obs_over_implied=float(np.median(rr)), min=float(rr.min()), max=float(rr.max()),
    per_model=rows, note="logit-정규 템플릿 효과(σ² = Table 3)로 예측한 세트 SD 대비 관측 SD. 비율 > 1이면 템플릿 내부(변형 간) 추가 이질성")
# γ 보정이 변이 효과의 로그 오즈를 얼마나 줄이나
fr={k:float(1-math.log(b)/math.log(a)) for k,(a,b) in GAMMA.items()}
out["B_gamma_fraction_explained"]=dict(per_model=fr, median=float(np.median(list(fr.values()))), mean=float(np.mean(list(fr.values()))))
# 원 논문 vs 재현 이탈
M={r[0]:r for r in ORIG}
pairs=[("gemma-2b","Gemma2b"),("gemma-2b-it","Gemma2b-it"),("gemma-7b","Gemma-7b"),("gemma-7b-it","Gemma-7b-it"),("gemma-2-2b","Gemma2-2b"),
("gemma-2-2b-it","Gemma2-2b-it"),("gemma-2-9b","Gemma2-9b"),("gemma-2-9b-it","Gemma2-9b-it"),("gemma-2-27b-it","Gemma2-27b-it"),("phi-2","Phi-2"),
("Phi-3-mini-128k","Phi-3-mini-128k"),("Phi-3-medium-128k","Phi-3-medium-128k"),("Phi-3.5-mini","Phi-3.5-mini"),("Mistral-7B-v0.1","Mistral-7b-v0.1"),
("Mistral-7B-Inst-v0.1","Mistral-7b-inst-v0.1"),("Mistral-7B-v0.3","Mistral-7b-v0.3"),("Mistral-7B-Inst-v0.3","Mistral-7b-inst-v0.3"),
("Mathstral-7B","Mathstral-7b"),("Meta-Llama-3-8B","Llama3-8b"),("Meta-Llama-3-8B-Inst","Llama3-8b-inst")]
R={r[0]:r for r in RE}
dod=[]; rows=[]
for a,b in pairs:
    dm=M[b][1]-M[b][2]; do=R[a][1]-R[a][2]; dod.append(do-dm)
    rows.append(dict(model=a,delta_orig=dm,delta_reeval=do,base_orig=M[b][1],base_reeval=R[a][1],sym_orig=M[b][2],sym_reeval=R[a][2]))
dod=np.array(dod)
bb=np.array([r["base_reeval"]-r["base_orig"] for r in rows]); ss=np.array([r["sym_reeval"]-r["sym_orig"] for r in rows])
cl=np.array([a for a,_ in pairs]); ok=np.array([b not in DUP for _,b in pairs])
out["C_reproduction_gap"]=dict(n=20, mean_delta_of_delta=float(dod.mean()), sd_delta_of_delta=float(dod.std(ddof=1)),
    mean_abs_base_gap=float(np.abs(bb).mean()), max_abs_base_gap=float(np.abs(bb).max()), mean_abs_sym_gap=float(np.abs(ss).mean()), max_abs_sym_gap=float(np.abs(ss).max()),
    corr_delta_orig_vs_reeval=float(np.corrcoef([r["delta_orig"] for r in rows],[r["delta_reeval"] for r in rows])[0,1]),
    corr_delta_clean=float(np.corrcoef(np.array([r["delta_orig"] for r in rows])[ok],np.array([r["delta_reeval"] for r in rows])[ok])[0,1]),
    mean_delta_orig=float(np.mean([r["delta_orig"] for r in rows])), mean_delta_reeval=float(np.mean([r["delta_reeval"] for r in rows])),
    mean_delta_orig_clean=float(np.mean(np.array([r["delta_orig"] for r in rows])[ok])), n_clean=int(ok.sum()), per_model=rows)

json.dump(out,open("analysis/recompute_results.json","w"),ensure_ascii=False,indent=1)
print(json.dumps({k:v for k,v in out.items() if k not in("B_glmm_implied_sd","B_z_vs_glmm") and not isinstance(v,list)},ensure_ascii=False,indent=1)[:9000])
