"""논문 그림 3(plots/isoflops.pdf, arXiv 소스)의 벡터 마커에서 (예산, r, N, 검증 손실) 116점을 읽는다.
그림 9(fit_predicted_vs_actual.pdf)의 x축(실측 손실)과 교차 확인한다. 입력: .scratch/src/plots/*.pdf
"""
import fitz, json, math, sys, os
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(here, '..', '.scratch', 'src', 'plots')
# 표 7: s별 비임베딩 고유 파라미터(M), r=1,2,4,8
T7N = {6:(35.4,21.5,14.5,10.9),8:(62.9,38.3,25.7,19.4),10:(98.3,59.8,40.2,30.3),12:(141.6,86.1,57.8,43.7),
 14:(192.7,117.2,78.7,59.4),16:(251.7,153.1,102.8,77.6),18:(318.6,193.8,130.1,98.2),20:(393.3,239.2,160.6,121.3),
 24:(566.3,344.5,231.2,174.6),28:(770.8,468.9,314.7,237.7),34:(1136.5,691.4,464.1,350.4)}
# 표 7 오른쪽: r=1 학습 토큰(B). 예산 순서 4.64e17, 1e18, 2.15e18, 4.64e18, 1e19, 2.15e19
T7D = {6:(0.98,2.10,None,None,None,None),8:(0.64,1.36,2.95,None,None,None),10:(0.45,0.97,2.08,4.49,None,None),
 12:(0.34,0.72,1.55,3.34,7.13,None),14:(None,0.56,1.20,2.59,None,None),16:(None,None,0.96,2.07,4.43,None),
 18:(None,None,None,1.70,3.62,7.78),20:(None,None,None,1.42,3.05,None),24:(None,None,None,None,2.20,4.71),
 28:(None,None,None,None,None,3.58),34:(None,None,None,None,None,2.52)}
BUDGETS=[4.64e17,1e18,2.15e18,4.64e18,1e19,2.15e19]
COL=[(0.2667,0.0039,0.3294),(0.2314,0.3216,0.5451),(0.1294,0.5686,0.5490),(0.3686,0.7882,0.3843),(0.9922,0.9059,0.1451),(0.5019,0.5020,0.5019)]
def budget_of(c):
    for i,k in enumerate(COL):
        if all(abs(a-b)<0.01 for a,b in zip(c,k)): return i
def main():
    p=fitz.open(os.path.join(SRC,'isoflops.pdf'))[0]
    x7,x8=73.4736,291.5820; y23,y30=273.7334,34.1381
    px=lambda x:10**(7+(x-x7)/(x8-x7))
    ly=lambda y:2.3+(y23-y)/(y23-y30)*0.7
    pts=[]
    for d in p.get_drawings():
        if d['type']=='fs' and len(d['items'])==8 and d['fill'] and budget_of(d['fill']) is not None:
            r=d['rect']; pts.append((budget_of(d['fill']),px((r.x0+r.x1)/2)/1e6,ly((r.y0+r.y1)/2)))
    rows=[]; bad=0
    for b,N,L in pts:
        best=None
        for s,ns in T7N.items():
            for ri,rr in enumerate((1,2,4,8)):
                e=abs(math.log(N/ns[ri]))
                if best is None or e<best[0]: best=(e,s,rr,ns[ri])
        e,s,rr,Nt=best
        if e>0.02: bad+=1
        rows.append(dict(b=b,C=BUDGETS[b],s=s,r=rr,N_M=Nt,N_read=round(N,2),L=round(L,4),snap_err=round(e,4)))
    return rows,bad
if __name__=='__main__':
    rows,bad=main()
    from collections import Counter
    print(len(rows),'points; snap_err>0.02:',bad,'; max snap err',max(r['snap_err'] for r in rows))
    print(Counter((r['b']) for r in rows)); print(Counter(r['r'] for r in rows))
    json.dump(rows,open(os.path.join(here,'..','.scratch','points_raw.json'),'w'),indent=0)
