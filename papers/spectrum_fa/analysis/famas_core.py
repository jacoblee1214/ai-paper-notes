"""FAMAS 스펙트럼 단계의 재구현 (공개 저장소의 llm_cluster 궤적에서, 모델 호출 없음).

공식 코드(`code/spectrum/{sbfl_martix,failure_attribution,formulas}.py`, `code/evaluation/metric.py`)를
정적으로 읽고 같은 계산을 numpy로 옮긴 것이다. 공식 코드는 실행하지 않았다.
"""
import json, math, os
import numpy as np

ROOT_DEFAULT = "data/trajectories"
GROUPS = {
    "hand_crafted": ["gaia_level1", "gaia_level2", "gaia_level3", "assistantbench_medium", "assistantbench_hard"],
    "algorithm_generated": ["algorithmgenerated_plan", "algorithmgenerated_normal"],
}


def load_task(tdir, group_dir):
    """한 과제의 21개 궤적(0..19 재실행, 20 원본 실패)과 통과 여부를 읽는다."""
    res = []
    with open(os.path.join(tdir, "answers.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("[Expected Answer]:"):
                break
            parts = line.strip().split("###")
            if len(parts) >= 3:
                res.append(parts[1].strip() == "True")
    files = sorted(int(x[:-6]) for x in os.listdir(os.path.join(tdir, "llm_cluster")) if x.endswith(".jsonl") and x[:-6].isdigit())
    trajs = []  # 궤적마다 (agent, action, state) 튜플의 순서 있는 목록
    for i in files:
        steps = []
        with open(os.path.join(tdir, "llm_cluster", f"{i}.jsonl"), encoding="utf-8") as f:
            if group_dir != "algorithmgenerated_plan":
                next(f, None)  # 공식 코드: plan 그룹을 뺀 모든 그룹은 첫 줄(사용자 요청)을 버린다
            for line in f:
                try:
                    o = json.loads(line)
                    t = (o["agent"], o["action"], o["state"])
                except Exception:
                    continue
                if t[0] == "Computer_terminal":
                    continue
                steps.append(t)
        trajs.append(steps)
    return res, trajs


def build_matrix(trajs):
    uni = sorted({t for tr in trajs for t in tr}, key=lambda x: (x[0], x[1], x[2]))
    idx = {t: i for i, t in enumerate(uni)}
    M = np.zeros((len(uni), len(trajs)), dtype=np.int64)
    for j, tr in enumerate(trajs):
        for t in tr:
            M[idx[t], j] += 1
    return uni, idx, M


def _formula(name, ncf, ncs, Nf, Ns):
    """formulas.py의 weight=1, mpIDF=1 경로. 입력은 배열(삼각 형태 동일)."""
    ncf = np.asarray(ncf, float); ncs = np.asarray(ncs, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if name == "ochiai":
            v = ncf / np.sqrt((ncf + (Nf - ncf)) * (ncf + ncs))
            return np.where((ncf + ncs == 0) | (Nf == 0), 0.0, v)
        if name == "tarantula":
            if Nf == 0 or Ns == 0:
                return np.zeros_like(ncf)
            fr = ncf / ((Nf - ncf) + ncf); pr = ncs / (ncs + (Ns - ncs))
            return np.where(fr + pr == 0, 0.0, fr / (fr + pr))
        if name == "jaccard":
            d = ncf + ncs + (Nf - ncf)
            return np.where(d == 0, 0.0, ncf / d)
        if name == "dstar2":
            d = ncs + (Nf - ncf)
            return np.where(d == 0, np.inf, ncf ** 2 / np.where(d == 0, 1, d))
        if name == "kulczynski2":
            d1 = ncf + (Nf - ncf); d2 = ncf + ncs
            return np.where((d1 == 0) | (d2 == 0), 0.0, 0.5 * (ncf / d1 + ncf / d2))
    raise ValueError(name)


def score_failed(M, uni, ok, j, formula="kulczynski2", use_lambda=True, use_beta=True, use_gamma=True, lam=0.9):
    """원본 실패 궤적 j 의 튜플에 대한 의심도 벡터 (failure_attribution.py compute_spectrum_score 와 동일)."""
    ok = np.asarray(ok, bool)
    cov = M != 0
    ncf = (cov & ~ok[None, :]).sum(1).astype(float)
    ncs = (cov & ok[None, :]).sum(1).astype(float)
    Nf = float((~ok).sum()); Ns = float(ok.sum())
    nc = ncf + ncs
    wf = np.where(cov & ~ok[None, :], lam ** (M - 1.0), 0.0).sum(1)
    ws = np.where(cov & ok[None, :], lam ** (M - 1.0), 0.0).sum(1)
    w_Nf = Nf - ncf + wf; w_Ns = Ns - ncs + ws
    if not use_lambda:
        s = _formula(formula, ncf, ncs, Nf, Ns)
    else:
        s = _formula(formula, wf, ws, w_Nf, w_Ns)
    m = M[:, j].astype(float)
    if use_lambda:
        if lam == 1:
            s = s * m
        else:
            s = np.where(m != 0, s * (1 + np.log(np.maximum(m, 1)) / np.log(1 / lam)), s)
    # 에이전트 단위 합계
    agents = [t[0] for t in uni]
    pres = {}; cnt = {}
    for a in set(agents):
        rows = [i for i, x in enumerate(agents) if x == a]
        pres[a] = int((cov[rows, :].any(0)).sum())
        cnt[a] = float(M[rows, :].sum())
    g = np.array([nc[i] / pres[agents[i]] for i in range(len(uni))])
    b = np.array([M[i, :].sum() / cnt[agents[i]] for i in range(len(uni))])
    on = m != 0
    if use_gamma:
        s = np.where(on, s * (1 + g), s)
    if use_beta:
        s = np.where(on, s * (1 + b), s)
    return s


def avg_rank_desc(vals):
    """scipy rankdata(-v, 'average') 와 같은 1부터 시작하는 평균 순위."""
    v = -np.asarray(vals, float)
    order = np.argsort(v, kind="stable")
    ranks = np.zeros(len(v)); i = 0
    while i < len(order):
        k = i
        while k + 1 < len(order) and v[order[k + 1]] == v[order[i]]:
            k += 1
        ranks[order[i:k + 1]] = (i + 1 + k + 1) / 2.0
        i = k + 1
    return ranks


def attribute(tr_orig, uni, idx, scores):
    """원본 실패 궤적의 고유 튜플들에 대한 순위. (튜플 목록, 평균 순위 배열)"""
    cand = sorted(set(tr_orig), key=lambda x: (x[0], x[1], x[2]))
    sc = np.array([scores[idx[t]] for t in cand])
    return cand, avg_rank_desc(sc)


def hits(cand, ranks, gt_triple, gt_agent):
    """공식 metric.py 와 같은 판정(관대: int(평균순위)==1, 즉 2-동률 포함)과 논문 본문의 엄격 판정(동률 없는 1위)."""
    ir = np.array([int(r) for r in ranks])
    lenient_act = any(c == gt_triple and ir[i] == 1 for i, c in enumerate(cand))
    lenient_ag = any(c[0] == gt_agent and ir[i] <= 1 for i, c in enumerate(cand))
    top = np.where(ranks == 1.0)[0]
    strict_act = len(top) == 1 and cand[top[0]] == gt_triple
    strict_ag = len(top) == 1 and cand[top[0]][0] == gt_agent
    return dict(len=int(lenient_act), lag=int(lenient_ag), sa=int(strict_act), sg=int(strict_ag),
                ntop=int(len(top)), ncand=len(cand))
