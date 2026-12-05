"""RQ2 근사 점검: 롤아웃 단위 특성만으로 (저장소 단위 10-fold 교차검증) 공식 해결을 예측.
논문의 공변량(과제 수준)은 공개 파일에 없어 층·팔·반복만 쓴 근사입니다. 연관 분석이며 인과 주장이 아닙니다."""
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
HERE=os.path.dirname(os.path.abspath(__file__))
R=[json.loads(l) for l in open(os.path.join(HERE,'..','data','rollouts.jsonl'))]
C=[r for r in R if r['experiment']=='confirmatory' and r['status']=='complete']
y=np.array([r['official_resolved'] for r in C]); g=np.array([r['repo'] for r in C])
def X(feats): return np.array([[f(r) for f in feats] for r in C],float)
cov=[lambda r:r['stratum']=='clean_verified', lambda r:r['arm']=='static_reminder', lambda r:r['arm']=='bug_contrast_feedback']
ev1=[lambda r:r['EIC']]
ev2=[lambda r:r['EIC'],lambda r:r['bd_any'],lambda r:np.log1p(r['machine_event_count']),lambda r:np.log1p(r['mv_positive_count']),lambda r:np.log1p(r['bd_event_count'])]
def cv(Xm):
    p=np.zeros(len(y))
    for tr,te in GroupKFold(10).split(Xm,y,g):
        m=LogisticRegression(C=1.0,max_iter=500).fit(Xm[tr],y[tr]); p[te]=m.predict_proba(Xm[te])[:,1]
    return brier_score_loss(y,p),roc_auc_score(y,p)
res={}
for name,f in [('cov_only',cov),('cov+EIC',cov+ev1),('cov+evidence_counts',cov+ev2)]:
    b,a=cv(X(f)); res[name]={'brier':round(b,4),'auroc':round(a,3)}
res['constant_brier']=round(float(y.mean()*(1-y.mean())),4)
# 과제 부트스트랩 없이 단순 연관: 이벤트 수와 해결
for k in ['machine_event_count','mv_positive_count','bd_event_count']:
    from scipy.stats import spearmanr
    res['spearman_'+k]=[round(float(x),3) for x in spearmanr([r[k] for r in C],y)]
json.dump(res,open(os.path.join(HERE,'rq2_check_results.json'),'w'),indent=1); print(json.dumps(res,indent=1))
