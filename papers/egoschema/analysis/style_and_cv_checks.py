"""R3·R5: (R3) 정답 공개 500문항과 비공개 4,531문항의 보기 문체 차이를 집계로 비교하고,
(R5) 보기 표면 특징 조합의 영상 단위 교차검증 조건부 로짓(보기 5개 소프트맥스)으로 상한을 구한다.
문항·보기 원문은 출력하지 않고 집계만 낸다. numpy, scipy만 쓴다. 결과: style_and_cv_results.json
실행: OMP_NUM_THREADS=1 python3 analysis/style_and_cv_checks.py (data/ 3개 파일 필요)
"""
import collections, json, math, os, re
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
Q = json.load(open(os.path.join(D, "questions.json")))
A = json.load(open(os.path.join(D, "subset_answers.json")))
U = json.load(open(os.path.join(D, "uid_to_ego4d.json")))
OPT = [f"option {i}" for i in range(5)]
tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
out = {}

# ---------------- R3 ----------------
def qfeat(x):
    opts = [x[o] for o in OPT]
    return {
        "mean_chars": np.mean([len(o) for o in opts]),
        "mean_words": np.mean([len(tok(o)) for o in opts]),
        "mean_commas": np.mean([o.count(",") for o in opts]),
        "mean_sentences": np.mean([max(1, len(re.findall(r"[.!?](?:\s|$)", o))) for o in opts]),
        "share_opts_start_C": np.mean([o.startswith("C ") for o in opts]),
        "share_opts_start_The": np.mean([o.lower().startswith("the ") for o in opts]),
        "share_opts_end_period": np.mean([o.rstrip().endswith(".") for o in opts]),
        "share_opts_with_participle_clause": np.mean([bool(re.search(r",\s*\w+ing\b", o)) for o in opts]),
        "q_words": len(tok(x["question"])),
    }

F = {x["q_uid"]: qfeat(x) for x in Q}
sub = [k for k in F if k in A]
hid = [k for k in F if k not in A]
r3 = {}
for f in next(iter(F.values())):
    a = np.array([F[k][f] for k in sub]); b = np.array([F[k][f] for k in hid])
    t = stats.ttest_ind(a, b, equal_var=False)
    sp = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    r3[f] = {"mean_500": float(a.mean()), "mean_4531": float(b.mean()), "welch_t": float(t.statistic),
             "p": float(t.pvalue), "cohen_d": float((a.mean() - b.mean()) / sp)}
# 첫 단어 분포(상위 어휘만, 개수 집계) 카이제곱: 5개 보기 첫 토큰
def first_tokens(keys):
    c = collections.Counter()
    for k in keys:
        pass
    return c
qd = {x["q_uid"]: x for x in Q}
def fw(keys):
    c = collections.Counter()
    for k in keys:
        for o in OPT:
            t = tok(qd[k][o]); c[t[0] if t else ""] += 1
    return c
c1, c2 = fw(sub), fw(hid)
top = [w for w, _ in (c1 + c2).most_common(12)]
tab = np.array([[c1[w] for w in top] + [sum(c1.values()) - sum(c1[w] for w in top)],
                [c2[w] for w in top] + [sum(c2.values()) - sum(c2[w] for w in top)]], float)
chi = stats.chi2_contingency(tab)
r3["first_word_chi2"] = {"n_categories": tab.shape[1], "chi2": float(chi[0]), "dof": int(chi[2]), "p": float(chi[1]),
                         "cramers_v": float(math.sqrt(chi[0] / (tab.sum() * (min(tab.shape) - 1))))}
# 문항 수준 분류: 단일 특징 AUC(= Mann-Whitney U/(n1 n2)), 닫힌 식
aucs = {}
for f in F[sub[0]]:
    a = np.array([F[k][f] for k in sub]); b = np.array([F[k][f] for k in hid])
    u = stats.mannwhitneyu(a, b).statistic
    aucs[f] = float(u / (len(a) * len(b)))
r3["single_feature_auc_500_vs_4531"] = aucs
r3["note"] = "500문항은 보기 길이와 쉼표 수 등이 달라 공개 부분집합이 무작위 표본이 아닐 수 있다. 효과 크기(cohen_d)와 AUC로 어느 특징이 분리에 기여하는지 본다. 원인(생성 LLM 혼합, 프롬프트 세트)은 이 자료로 구분되지 않는다."
out["R3_style_500_vs_4531"] = r3

# ---------------- R5 ----------------
def feats(x):
    opts = [x[o] for o in OPT]
    T = [tok(o) for o in opts]; S = [set(t) for t in T]
    qt = set(tok(x["question"]))
    L = np.array([len(o) for o in opts], float)
    rank_short = np.argsort(np.argsort(L)) / 4.0  # 0=가장 짧음
    jac = np.array([np.mean([len(S[i] & S[j]) / max(1, len(S[i] | S[j])) for j in range(5) if j != i]) for i in range(5)])
    qov = np.array([len(S[i] & qt) / max(1, len(S[i])) for i in range(5)])
    sent = np.array([max(1, len(re.findall(r"[.!?](?:\s|$)", o))) for o in opts], float)
    cpre = np.array([o.startswith("C ") for o in opts], float)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    second_short = (np.argsort(np.argsort(L)) == 1).astype(float)
    longest = (np.argsort(np.argsort(L)) == 4).astype(float)
    return {"len_z": z(L), "len_rank": rank_short, "second_shortest": second_short, "longest": longest,
            "sentences": z(sent), "C_prefix": cpre, "q_overlap": z(qov), "jaccard_central": z(jac)}

keys = sorted(sub)
FE = [feats(qd[k]) for k in keys]
y = np.array([A[k] for k in keys])
vid = np.array([U[k]["video_uid"] for k in keys])
pos = np.eye(5)  # 위치 더미는 쓰지 않음(정답 위치 분포가 균일, 03 3절)


def design(names):
    return np.stack([np.stack([f[n] for n in names], axis=1) for f in FE])  # (N,5,d)


def fit(X, y, l2=1.0, iters=300):
    w = np.zeros(X.shape[2])
    for _ in range(iters):  # 전 배치 경사 하강
        s = X @ w
        s -= s.max(1, keepdims=True)
        p = np.exp(s); p /= p.sum(1, keepdims=True)
        g = -(X[np.arange(len(y)), y] - (p[..., None] * X).sum(1)).mean(0) + l2 * w / len(y)
        w -= 0.5 * g
    return w


def cv(names, folds=5, seed=0):
    X = design(names)
    uv = sorted(set(vid)); rng = np.random.RandomState(seed); rng.shuffle(uv)
    fold_of = {v: i % folds for i, v in enumerate(uv)}
    f = np.array([fold_of[v] for v in vid])
    hit = 0.0
    for k in range(folds):
        tr, te = f != k, f == k
        w = fit(X[tr], y[tr])
        s = X[te] @ w
        hit += (s.argmax(1) == y[te]).sum()  # 동점은 사실상 없음(연속 점수), 이진 특징만이면 argmax가 첫 최대를 택함
    return hit / len(y)


def cv_tie_aware(names, folds=5, seed=0):
    X = design(names)
    uv = sorted(set(vid)); rng = np.random.RandomState(seed); rng.shuffle(uv)
    fold_of = {v: i % folds for i, v in enumerate(uv)}
    f = np.array([fold_of[v] for v in vid])
    tot = 0.0
    for k in range(folds):
        tr, te = f != k, f == k
        w = fit(X[tr], y[tr]); s = X[te] @ w
        best = np.isclose(s, s.max(1, keepdims=True))
        tot += sum((1.0 / b.sum()) if b[yy] else 0.0 for b, yy in zip(best, y[te]))
    return tot / len(y)


def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


sets = {
    "length_only(len_z)": ["len_z"],
    "length_rank_dummies(second_shortest, longest)": ["second_shortest", "longest"],
    "length+rank dummies": ["len_z", "second_shortest", "longest"],
    "+sentences+C_prefix": ["len_z", "second_shortest", "longest", "sentences", "C_prefix"],
    "all_surface": ["len_z", "second_shortest", "longest", "sentences", "C_prefix", "q_overlap", "jaccard_central"],
    "no_length(sentences,C_prefix,q_overlap,jaccard)": ["sentences", "C_prefix", "q_overlap", "jaccard_central"],
}
r5 = {"n": len(y), "n_source_videos": len(set(vid)), "folds": 5, "group": "원본 영상(video_uid)", "l2": 1.0, "feature_sets": {}}
for name, ns in sets.items():
    accs = [cv_tie_aware(ns, seed=s) for s in range(5)]  # 영상 분할 시드 5개(몬테카를로가 아니라 분할 반복)
    m = float(np.mean(accs))
    r5["feature_sets"][name] = {"cv_acc_mean_over_5_splits": m, "min": float(min(accs)), "max": float(max(accs)),
                                "wilson95_at_mean": wilson(round(m * len(y)), len(y))}
r5["note"] = ("조건부 로짓(보기 5개 소프트맥스), 5겹, 같은 원본 영상은 같은 겹, 분할 시드 5개의 평균. 'second_shortest' 더미는 같은 500문항의 앞선 분석(길이 순위 표)에서 "
              "발견한 규칙이라 사후 선택의 낙관이 있다. 겹 안 학습은 가중치만 맞추고 특징 집합은 사전에 정한 6개다. 길이 단일 선형 특징은 정답이 극단이 아닌 두 번째로 짧은 보기에 몰려 선형으로 담기지 않는다.")
out["R5_surface_logit_cv"] = r5
json.dump(out, open(os.path.join(HERE, "style_and_cv_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
