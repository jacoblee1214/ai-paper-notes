"""Lee et al. 2022 "Deduplicating Training Data Makes Language Models Better" (arXiv:2107.06499)의 최소 구현.

학습도 추론도 데이터셋 다운로드도 하지 않는다. 토큰 id 배열(정수) 위에서 두 도구를 순수 파이썬(numpy)으로 짠 토이다.

  ExactSubstr (§4.1): 문서를 이어 붙인 열 S의 접미사 배열 + LCP 배열을 만들어 길이 k(논문 50토큰) 이상
                      겹치는 부분 문자열을 찾아 지운다. 접미사 배열은 접두사 배가(prefix doubling), LCP는 Kasai.
  NearDup (§4.2, 부록 A): 5-gram 집합 -> MinHash 서명(해시 9,000개) -> 20개씩 450 밴드의 LSH ->
                          실제 Jaccard와 편집 유사도 검증 -> 연결 성분으로 군집.

표기 주의: 논문은 "b = 20, r = 450, 확률 1-(1-s^b)^r"로 쓴다. 논문의 b는 밴드 하나의 해시 수(rows), r은 밴드 수(bands)다.
이 파일은 LSH의 일반 표기를 따라 rows = 20, bands = 450으로 쓴다(두 식은 같은 수다).
"""
import math

import numpy as np

# ------------------------------------------------------------------ 말뭉치 만들기 (합성)


def zipf_probs(vocab, a=1.0):
    p = 1.0 / np.arange(1, vocab + 1) ** a
    return p / p.sum()


def random_doc(rng, probs, length):
    return rng.choice(len(probs), size=length, p=probs).astype(np.int64)


def substitute(doc, n_sub, rng, vocab):
    """doc의 서로 다른 n_sub개 위치를 원래와 다른 토큰으로 바꾼 복사본(균등 분포에서 뽑음)."""
    out = doc.copy()
    if n_sub <= 0:
        return out
    pos = rng.choice(len(doc), size=n_sub, replace=False)
    new = rng.integers(0, vocab, size=n_sub)
    clash = new == out[pos]
    new[clash] = (new[clash] + 1) % vocab
    out[pos] = new
    return out


def build_stream(docs, vocab):
    """문서마다 앞에 고유 구분자(vocab + 문서 번호)를 붙여 이어 붙인다. 구분자가 고유하므로 일치가 문서 경계를 넘지 못한다.

    반환: (stream, doc_start) — doc_start[i]는 문서 i의 첫 토큰(구분자 다음) 위치.
    공식 코드도 문서 앞에 고유 번호가 든 구분자를 붙인다(scripts/load_dataset.py의 sep()).
    """
    parts, starts, pos = [], [], 0
    for i, d in enumerate(docs):
        parts.append(np.array([vocab + i], dtype=np.int64))
        parts.append(np.asarray(d, dtype=np.int64))
        starts.append(pos + 1)
        pos += 1 + len(d)
    return np.concatenate(parts), np.array(starts, dtype=np.int64)


# ------------------------------------------------------------------ 접미사 배열, LCP


def suffix_array(s):
    """접두사 배가로 만든 접미사 배열. s는 정수 1차원 배열. O(n log n) 정렬을 log(최장 반복)번 한다."""
    s = np.asarray(s, dtype=np.int64)
    n = len(s)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    _, rank = np.unique(s, return_inverse=True)
    rank = rank.astype(np.int64)
    sa = np.argsort(rank, kind="stable")
    if rank.max() == n - 1:
        return sa
    k = 1
    idx = np.arange(n)
    while True:
        second = np.zeros(n, dtype=np.int64)
        ok = idx + k < n
        second[ok] = rank[idx[ok] + k] + 1
        comb = rank * (n + 1) + second
        sa = np.argsort(comb, kind="stable")
        sc = comb[sa]
        new_rank = np.empty(n, dtype=np.int64)
        new_rank[sa] = np.concatenate(([0], np.cumsum(sc[1:] != sc[:-1])))
        rank = new_rank
        if rank.max() == n - 1:
            return sa
        k *= 2


def lcp_array(s, sa):
    """Kasai. lcp[r] = LCP(접미사 sa[r-1], 접미사 sa[r]), lcp[0] = 0."""
    n = len(s)
    rank = np.empty(n, dtype=np.int64)
    rank[sa] = np.arange(n)
    sl, rk, sal = np.asarray(s).tolist(), rank.tolist(), np.asarray(sa).tolist()
    out = [0] * n
    h = 0
    for i in range(n):
        r = rk[i]
        if r > 0:
            j = sal[r - 1]
            while i + h < n and j + h < n and sl[i + h] == sl[j + h]:
                h += 1
            out[r] = h
            if h > 0:
                h -= 1
        else:
            h = 0
    return np.array(out, dtype=np.int64)


def exact_substr_mask(stream, k, keep_first=True):
    """길이 k 이상 반복되는 부분 문자열이 덮는 위치의 불리언 마스크(True = 지움).

    keep_first=True : 같은 k-gram의 여러 번 나온 곳 중 열에서 가장 앞선 한 곳은 남긴다(논문 §4.1 서술: "한쪽에서 제거").
    keep_first=False: 반복되는 k-gram이 나온 모든 곳을 지운다(공식 코드의 collect가 하는 일, 04의 D5).
    """
    s = np.asarray(stream, dtype=np.int64)
    n = len(s)
    sa = suffix_array(s)
    lcp = lcp_array(s, sa)
    link = lcp >= k  # sa[r-1], sa[r]가 길이 k 이상 접두사를 공유
    in_run = link | np.concatenate((link[1:], [False]))
    flag = in_run.copy()
    if keep_first and in_run.any():
        run_id = np.cumsum(~link)  # 1부터
        boundaries = np.flatnonzero(~link)
        run_min = np.minimum.reduceat(sa, boundaries)[run_id - 1]
        flag &= sa != run_min
    start = np.zeros(n, dtype=bool)
    start[sa[flag]] = True
    c = np.concatenate(([0], np.cumsum(start.astype(np.int64))))  # c[i] = start[:i].sum()
    hi = np.arange(1, n + 1)  # 위치 i가 덮이는지: p in [i-k+1, i] 중 start가 있는가
    lo = np.maximum(hi - k, 0)
    return (c[hi] - c[lo]) > 0


def exact_substr_dedup(docs, vocab, k=50, keep_first=True):
    """문서 목록에서 길이 k 이상 반복 부분 문자열을 지운 문서 목록과 문서별 제거 마스크를 돌려준다."""
    stream, starts = build_stream(docs, vocab)
    mask = exact_substr_mask(stream, k, keep_first)
    new_docs, doc_masks = [], []
    for d, st in zip(docs, starts):
        m = mask[st : st + len(d)]
        doc_masks.append(m)
        new_docs.append(np.asarray(d)[~m])
    return new_docs, doc_masks


def repeated_window_mask_hash(stream, k, keep_first=True, base=0x9E3779B97F4A7C15 | 1):
    """검증용 기준값: 길이 k 창의 다항식 롤링 해시(mod 2^64)로 같은 k-gram을 찾아 같은 마스크를 만든다.

    접미사 배열을 쓰지 않는 독립 구현이다. 64비트 해시 충돌 확률은 무시한다(창이 n개면 n^2/2^65).
    """
    s = np.asarray(stream, dtype=np.uint64) + np.uint64(1)
    n = len(s)
    if n < k:
        return np.zeros(n, dtype=bool)
    b = np.uint64(base)
    pw = np.concatenate(([np.uint64(1)], np.cumprod(np.full(n, b, dtype=np.uint64))[:-1]))
    inv = pow(int(base), -1, 1 << 64)
    ipw = np.concatenate(([np.uint64(1)], np.cumprod(np.full(n, np.uint64(inv), dtype=np.uint64))[:-1]))
    pref = np.concatenate(([np.uint64(0)], np.cumsum(s * pw, dtype=np.uint64)))
    m = n - k + 1
    win = (pref[k : k + m] - pref[:m]) * ipw[:m]
    order = np.argsort(win, kind="stable")  # 같은 해시끼리는 위치 오름차순
    ws = win[order]
    same_prev = np.concatenate(([False], ws[1:] == ws[:-1]))
    same_next = np.concatenate((ws[1:] == ws[:-1], [False]))
    in_run = same_prev | same_next
    flag = in_run & same_prev if keep_first else in_run  # keep_first: 그룹의 첫 위치(가장 앞)만 남김
    start = np.zeros(n, dtype=bool)
    start[order[flag]] = True
    c = np.concatenate(([0], np.cumsum(start.astype(np.int64))))
    hi = np.arange(1, n + 1)
    lo = np.maximum(hi - k, 0)
    return (c[hi] - c[lo]) > 0


# ------------------------------------------------------------------ MinHash, LSH

_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)


def _mix(z):
    """splitmix64 마무리 함수(uint64 배열, 넘침은 모듈로 2^64)."""
    z = (z ^ (z >> _S30)) * _C1
    z = (z ^ (z >> _S27)) * _C2
    return z ^ (z >> _S31)


def ngram_hashes(tokens, n=5):
    """문서의 n-gram 집합을 64비트 해시 집합(정렬된 유일 값)으로 만든다. 논문은 공백 토큰의 5-gram에 tabulation 해시를 쓴다."""
    t = np.asarray(tokens, dtype=np.uint64) + np.uint64(1)
    m = len(t) - n + 1
    if m <= 0:
        return np.unique(_mix(t[:1] * np.uint64(0x9E3779B97F4A7C15))) if len(t) else np.zeros(0, dtype=np.uint64)
    h = _mix(t[:m])
    for j in range(1, n):
        h = _mix(h * np.uint64(0x100000001B3) + t[j : j + m])
    return np.unique(h)


def make_seeds(count, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 2**63, size=count, dtype=np.uint64)


def minhash_signature(shingles, seeds, chunk=3000):
    """각 시드가 하나의 해시 함수. 서명[h] = min_x mix(x xor seed_h). 반환 길이 = len(seeds)."""
    out = np.empty(len(seeds), dtype=np.uint64)
    sh = shingles[None, :]
    for a in range(0, len(seeds), chunk):
        sd = seeds[a : a + chunk, None]
        out[a : a + chunk] = _mix(sh ^ sd).min(axis=1)
    return out


def minhash_jaccard(sig_a, sig_b):
    return float(np.mean(sig_a == sig_b))


def jaccard(a, b):
    """정렬된 유일 배열 두 개의 Jaccard 지수."""
    inter = len(np.intersect1d(a, b, assume_unique=True))
    union = len(a) + len(b) - inter
    return inter / union if union else 1.0


def band_keys(sig, rows, bands):
    """서명을 rows개씩 bands개 밴드로 나눠 밴드마다 한 값으로 접는다. 같은 밴드 값이 하나라도 같으면 후보다."""
    assert len(sig) >= rows * bands
    m = sig[: rows * bands].reshape(bands, rows)
    key = np.zeros(bands, dtype=np.uint64)
    for j in range(rows):
        key = _mix(key * np.uint64(0x100000001B3) + m[:, j])
    return key


def lsh_prob(s, rows=20, bands=450):
    """Jaccard가 s인 두 문서가 후보가 될 확률 1 - (1 - s^rows)^bands."""
    s = np.asarray(s, dtype=float)
    with np.errstate(divide="ignore"):  # s = 1이면 log1p(-1) = -inf, 결과는 1
        return -np.expm1(bands * np.log1p(-(s**rows)))


def lsh_threshold(rows=20, bands=450):
    """S곡선이 가파르게 오르는 지점의 근사 (1/bands)^(1/rows). 여기서 확률은 1 - (1 - 1/bands)^bands ~ 1 - 1/e."""
    return (1.0 / bands) ** (1.0 / rows)


def edit_distance(a, b):
    """레벤시테인 거리(토큰 단위, 삽입·삭제·치환 비용 1)."""
    a, b = list(a), list(b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def edit_similarity(a, b):
    """논문 §4.2: 1 - EditDistance / max(|a|, |b|)."""
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - edit_distance(a, b) / m


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)  # 가장 앞 번호가 대표


def lsh_candidates(shingle_sets, rows=20, bands=450, seed=0):
    """문서마다 MinHash 서명 -> 밴드 키를 만들어 같은 밴드 값을 가진 문서 쌍(i < j)의 집합을 돌려준다."""
    seeds = make_seeds(rows * bands, seed)
    buckets = {}
    for i, h in enumerate(shingle_sets):
        keys = band_keys(minhash_signature(h, seeds), rows, bands)
        for b, kv in enumerate(keys.tolist()):
            buckets.setdefault((b, kv), []).append(i)
    cand = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                cand.add((members[x], members[y]))
    return cand


def neardup_verify(docs, shingle_sets, cand, jaccard_min=0.8, edit_min=0.8):
    """후보 쌍을 실제 Jaccard(>= jaccard_min)와 편집 유사도(> edit_min)로 거른다. 연결 성분의 대표는 가장 앞 번호.

    jaccard_min=0이면 부록 A의 Jaccard 검사를 건너뛰는 본문 §4.2의 서술(MinHash 일치 + 편집 유사도 > 0.8)이 된다.
    반환 dict: jaccard(후보 쌍별 실제 Jaccard), verified(간선), label(문서별 군집 대표), keep(대표 번호 목록).
    """
    uf = _UnionFind(len(docs))
    jac, verified = {}, set()
    for i, j in sorted(cand):
        jv = jaccard(shingle_sets[i], shingle_sets[j])
        jac[(i, j)] = jv
        if jv >= jaccard_min and edit_similarity(docs[i], docs[j]) > edit_min:
            verified.add((i, j))
            uf.union(i, j)
    label = np.array([uf.find(i) for i in range(len(docs))])
    return dict(jaccard=jac, verified=verified, label=label, keep=sorted(set(label.tolist())))


def neardup(docs, ngram=5, rows=20, bands=450, jaccard_min=0.8, edit_min=0.8, seed=0):
    """NearDup 전체 파이프라인(후보 -> 검증 -> 군집). 반환은 neardup_verify의 dict + candidates."""
    sh = [ngram_hashes(d, ngram) for d in docs]
    cand = lsh_candidates(sh, rows, bands, seed)
    out = neardup_verify(docs, sh, cand, jaccard_min, edit_min)
    out["candidates"] = cand
    return out
