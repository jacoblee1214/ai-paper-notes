"""Semantic Uncertainty (Kuhn, Gal, Farquhar, ICLR 2023)의 최소 구현. numpy만 씁니다.

NLI 모델, LLM 표본, 학습, 난수는 쓰지 않습니다. 입력은 고정된 배열입니다.
  - logp[m]     : 표본 m의 로그 확률(순서열 전체 합 또는 토큰 평균)
  - ent[i, j]   : 표본 i를 전제로 j를 가설로 본 NLI 라벨 (0 모순, 1 중립, 2 함의)
                  microsoft/deberta-large-mnli의 id2label과 같은 번호

구현하는 것
  1. 동치 판정 두 가지: 논문(양방향 함의) / 공식 코드(어느 쪽도 모순이 아니면 같음)
  2. 군집 알고리즘 세 가지: 논문 의도(첫 구성원과 비교) / 의사코드를 인쇄된 그대로 / 공식 코드의 쌍별 덮어쓰기
  3. 엔트로피 추정량: 논문 식 3(모집단 정의)·식 4(군집 균등 평균)·Nature 판 식 5(정규화한 Shannon)·
     이산 의미 엔트로피·공식 코드의 비정규 합(shift 5)
  4. M개 표본에서 식 4 추정량의 기댓값을 정확한 열거로 계산(표집 없음)
  5. AUROC(순위 합, 무승부 0.5)와 전수 쌍 계산
"""
from __future__ import annotations

import itertools
import math

import numpy as np

CONTRADICTION, NEUTRAL, ENTAILMENT = 0, 1, 2


# ------------------------------------------------------------------ 1. 동치 판정
def equivalent_paper(ent: np.ndarray, i: int, j: int) -> bool:
    """논문 4절: 두 방향 모두 entailment일 때만 같은 의미."""
    return bool(ent[i, j] == ENTAILMENT and ent[j, i] == ENTAILMENT)


def equivalent_code(ent: np.ndarray, i: int, j: int) -> bool:
    """공식 코드(get_semantic_similarities.py): 어느 한 방향이라도 contradiction(0)이면 다름, 아니면 같음.
    중립(1)은 같은 의미로 취급된다."""
    return bool(ent[i, j] != CONTRADICTION and ent[j, i] != CONTRADICTION)


# ------------------------------------------------------------------ 2. 군집 알고리즘
def cluster_first_member(n: int, equiv, order=None):
    """논문 의도: 처리 순서대로 보며, 이미 만든 각 군집의 첫 구성원과 비교해 처음 맞는 군집에 넣는다.
    맞는 군집이 없으면 새 군집. 반환: 군집(표본 번호의 집합)의 집합."""
    order = list(range(n)) if order is None else list(order)
    clusters: list[list[int]] = []
    for m in order:
        for c in clusters:
            if equiv(c[0], m):
                c.append(m)
                break
        else:
            clusters.append([m])
    return frozenset(frozenset(c) for c in clusters)


def cluster_as_printed(n: int, equiv, order=None):
    """Algorithm 1을 인쇄된 그대로 읽은 것: 군집 루프에 break가 없고, 루프 뒤의 C <- C u {s(m)}가
    조건 없이 실행된다. 표본이 맞는 모든 군집에 들어가고 자기 단독 군집도 만든다(분할이 아님).
    반환: (군집 목록, 분할인지 여부)."""
    order = list(range(n)) if order is None else list(order)
    clusters: list[list[int]] = [[order[0]]]
    for m in order[1:]:
        for c in list(clusters):
            if equiv(c[0], m):
                c.append(m)
        clusters.append([m])
    sets = [frozenset(c) for c in clusters]
    covered = [x for c in sets for x in c]
    is_partition = len(covered) == len(set(covered)) == n
    return sets, is_partition


def cluster_pairwise_overwrite(n: int, equiv, order=None):
    """공식 코드: ids = 0..n-1에서 시작해 i<j 모든 쌍을 보고, 맞으면 ids[j] = ids[i]로 덮어쓴다.
    j가 나중 i'와 또 맞으면 다시 덮어써 앞서 붙은 구성원과 갈라진다. 반환: 군집의 집합."""
    order = list(range(n)) if order is None else list(order)
    ids = {m: k for k, m in enumerate(order)}
    for a in range(n):
        for b in range(a + 1, n):
            i, j = order[a], order[b]
            if equiv(i, j):
                ids[j] = ids[i]
    groups: dict[int, list[int]] = {}
    for m, k in ids.items():
        groups.setdefault(k, []).append(m)
    return frozenset(frozenset(g) for g in groups.values())


def cluster_components(n: int, equiv):
    """순서에 무관한 대조: 동치 그래프의 연결 성분(추이 폐포)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if equiv(i, j):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for m in range(n):
        groups.setdefault(find(m), []).append(m)
    return frozenset(frozenset(g) for g in groups.values())


def labels_from_clusters(clusters, n: int) -> np.ndarray:
    """군집의 집합 -> 표본별 군집 번호(가장 작은 구성원 순). 분할일 때만 쓴다."""
    lab = np.full(n, -1)
    for k, c in enumerate(sorted(clusters, key=min)):
        for m in c:
            lab[m] = k
    assert (lab >= 0).all()
    return lab


# ------------------------------------------------------------------ 3. 엔트로피 추정량
def logsumexp(x) -> float:
    x = np.asarray(x, dtype=float)
    mx = x.max()
    return float(mx + np.log(np.exp(x - mx).sum()))


def cluster_log_mass(logp, labels) -> np.ndarray:
    """식 2: 군집 c의 로그 질량 = 군집에 든 표본들의 확률 합의 로그(표본 중복은 중복대로 더한다)."""
    logp = np.asarray(logp, dtype=float)
    labels = np.asarray(labels)
    return np.array([logsumexp(logp[labels == c]) for c in np.unique(labels)])


def shannon(p) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def predictive_entropy_sampled(logp) -> float:
    """식 1의 표본 추정: -(1/M) sum_m log p(s_m).  logp가 토큰 평균이면 길이 정규화 판."""
    return float(-np.mean(np.asarray(logp, dtype=float)))


def sequence_entropy_normalised(logp) -> float:
    """표본 질량을 합 1로 정규화한 뒤 순서열 수준 Shannon 엔트로피(정규화 플러그인 PE)."""
    logp = np.asarray(logp, dtype=float)
    return shannon(np.exp(logp - logsumexp(logp)))


def se_shannon(logp, labels) -> float:
    """Nature 판 식 5: 군집 질량을 합 1로 정규화해 Shannon 엔트로피."""
    lm = cluster_log_mass(logp, labels)
    return shannon(np.exp(lm - logsumexp(lm)))


def se_eq4(logp, labels) -> float:
    """ICLR 판 식 4: 서로 다른 군집 |C|개에 대해 -(1/|C|) sum_i log p(C_i | x). 정규화하지 않는다."""
    lm = cluster_log_mass(logp, labels)
    return float(-lm.mean())


def se_discrete(labels) -> float:
    """이산 의미 엔트로피(Nature 판): 군집별 표본 비율로 Shannon 엔트로피. 토큰 확률을 쓰지 않는다."""
    labels = np.asarray(labels)
    _, cnt = np.unique(labels, return_counts=True)
    return shannon(cnt / cnt.sum())


def se_official_code(avg_logp, labels, shift: float = 5.0) -> float:
    """공식 코드(compute_confidence_measure.py)의 predictive_entropy_over_concepts 한 행.
    군집 로그 질량(logsumexp, 표본 중복 포함) - shift를 만들고 -(평균)을 취한다. 정규화 없음."""
    lm = cluster_log_mass(avg_logp, labels) - shift
    return float(-lm.mean())


# ------------------------------------------------------------------ 4. 식 4 추정량의 정확한 기댓값
def _compositions(M: int, K: int):
    """합이 M인 길이 K의 음이 아닌 정수 벡터를 모두 열거한다."""
    if K == 1:
        yield (M,)
        return
    for k in range(M + 1):
        for rest in _compositions(M - k, K - 1):
            yield (k,) + rest


def exact_expectations(p, M: int):
    """참 군집 분포 p(합 1)에서 군집을 M번 독립으로 뽑는다고 할 때, 가능한 모든 개수 벡터를
    다항 확률로 가중해 더한 정확한 기댓값. 표집이 아니라 닫힌 합이다.
    반환 dict:
      H            참 엔트로피
      draw_mean    (1/M) sum_m -log p(C_m)            (중복을 세는 평균, 식 3의 정의에 맞는 표본 평균)
      eq4_distinct -(1/|D|) sum_{c in D} log p(c)     (논문 식 4: 서로 다른 군집만 한 번씩, p(c)는 참값)
      plugin_disc  표본 비율의 Shannon (이산 의미 엔트로피)
    """
    p = np.asarray(p, dtype=float)
    K = len(p)
    logp = np.log(p)
    lgM = math.lgamma(M + 1)
    out = dict(H=shannon(p), draw_mean=0.0, eq4_distinct=0.0, plugin_disc=0.0)
    for cnt in _compositions(M, K):
        cnt_a = np.array(cnt)
        lw = lgM - sum(math.lgamma(c + 1) for c in cnt) + float((cnt_a * logp).sum())
        w = math.exp(lw)
        present = cnt_a > 0
        out["draw_mean"] += w * float(-(cnt_a * logp).sum() / M)
        out["eq4_distinct"] += w * float(-logp[present].mean())
        out["plugin_disc"] += w * shannon(cnt_a / M)
    return out


# ------------------------------------------------------------------ 5. AUROC
def auroc(score, positive) -> float:
    """P(positive의 점수 > negative의 점수) + 0.5 P(같음). 순위 합(평균 순위)으로 계산."""
    score = np.asarray(score, dtype=float)
    positive = np.asarray(positive).astype(bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("양성과 음성이 모두 필요")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_bruteforce(score, positive) -> float:
    score = np.asarray(score, dtype=float)
    positive = np.asarray(positive).astype(bool)
    pos, neg = score[positive], score[~positive]
    tot = 0.0
    for a in pos:
        for b in neg:
            tot += 1.0 if a > b else 0.5 if a == b else 0.0
    return tot / (len(pos) * len(neg))


def auroc_uncertainty(uncertainty, correct) -> float:
    """불확실성이 틀린 답을 가려내는 AUROC. 공식 코드는 roc_auc_score(1 - correct, score)와 같다."""
    return auroc(uncertainty, 1 - np.asarray(correct).astype(int))


# ------------------------------------------------------------------ 6. 분할 열거(시험용)
def set_partitions(items):
    """집합의 모든 분할을 열거한다(Bell 수)."""
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for k in range(len(part)):
            yield part[:k] + [[first] + part[k]] + part[k + 1 :]


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """AUROC의 표준오차 근사(Hanley-McNeil 1982). 짝 비교 상관은 따로 필요하다."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return math.sqrt(var)
