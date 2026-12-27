"""이후 문헌 본문의 식과 우리 검산 대조 (numpy, 고정 시드, 1초 미만).
(1) Flash-GDN2 식 (11)의 Q(b) <= 1이 ||(I - k(b*k)^T) D||_2 <= 1과 같은 판정인지와 보조정리 1,
(2) KDA+ 정리 3.1의 스펙트럼 놈 식이 우리 닫힌 꼴(03 §4)과 같은 값인지,
(3) QED의 erase 벡터가 고유값 1-a(=1-mu)는 그대로 두고 특이값을 어떻게 바꾸는지.
실행: python analysis/gdn2_later_lit_check.py"""
from pathlib import Path
import numpy as np, math, json
rng=np.random.default_rng(7)
out={}
# (1) Flash-GDN2 Eq.(11): ||A D||_2<=1 iff Q(b)<=1 ; and Lemma 1 ||M||^2 <= max(1,Q)
d=64; n=3000; mism=0; lem=0; nin=0; maxratio=0
for _ in range(n):
    k=rng.standard_normal(d); k/=np.linalg.norm(k)
    g=-10**rng.uniform(-3,0.5,d)*rng.uniform(0.3,1,d)
    b=rng.uniform(0,1,d)*(rng.random()<0.5)+rng.uniform(0,1,d)*(rng.random()<0.5)
    b=np.clip(b,0,1)
    D=np.diag(np.exp(g)); A=np.eye(d)-np.outer(k,b*k)
    s=np.linalg.norm(A@D,2)
    phi=1/np.expm1(-2*g); p=k**2*phi; S=p.sum(); bb=(p*b).sum()/S
    Q=(p*(b-bb)**2).sum()+S/(1+S)*(1-bb)**2
    mism+=int((s<=1+1e-12)!=(Q<=1+1e-12)); nin+=int(Q<=1)
    lem+=int(s**2>max(1,Q)+1e-9); maxratio=max(maxratio,s**2/max(1,Q))
out["flash_Q_vs_norm"]={"rows":n,"decision_mismatch":mism,"rows_Q_le_1":nin,"lemma1_violations":lem,"max_norm2_over_max1Q":maxratio}
# (2) KDA+ Thm 3.1 formula vs numeric and vs our closed form
err=0;err2=0
for _ in range(500):
    k=rng.standard_normal(d); k/=np.linalg.norm(k); b=rng.uniform(0,1,d); a=b*k
    mu=k@a; gam=np.linalg.norm(a-mu*k)
    f=(math.sqrt(mu**2+gam**2)+math.sqrt((2-mu)**2+gam**2))/2
    s=np.linalg.norm(np.eye(d)-np.outer(k,a),2)
    aa=float(np.sum(b*k*k)); nu=float(np.sum(b*b*k*k))
    s2,pp=2-2*aa+nu,abs(1-aa); cl=0.5*(math.sqrt(s2+2*pp)+math.sqrt(max(s2-2*pp,0)))
    err=max(err,abs(f-s)); err2=max(err2,abs(cl-s))
out["kda_plus_thm31_max_err"]=err; out["our_closed_form_max_err"]=err2
# (3) QED: a' = b*k + lam*Pperp(b*q): mu unchanged, gamma grows -> sigma1 up
up=0;same_mu=0;N=1000;lam=0.25
for _ in range(N):
    k=rng.standard_normal(d); k/=np.linalg.norm(k); q=rng.standard_normal(d); q/=np.linalg.norm(q)
    b=rng.uniform(0,1,d); a0=b*k; x=b*q; dd=x-k*(k@x); a1=a0+lam*dd
    same_mu+=int(abs(k@a1-k@a0)<1e-12)
    s0=np.linalg.norm(np.eye(d)-np.outer(k,a0),2); s1=np.linalg.norm(np.eye(d)-np.outer(k,a1),2)
    up+=int(s1>=s0-1e-12)
out["qed_mu_unchanged"]=f"{same_mu}/{N}"; out["qed_sigma1_not_lower"]=f"{up}/{N}"
print(json.dumps(out,indent=1))
Path(__file__).with_name("gdn2_later_lit_check_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
