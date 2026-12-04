"""minimal_impl.py의 핵심 성질을 확인하는 pytest.

경험 비율은 고정 시드 한 번의 결정적 계산이다(반복 시뮬레이션이 아님). 허용 범위는 이항·표본 분산의 표준오차로 정했다.
실행(저장소 루트에서): python -m pytest dedup/analysis -q
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import minimal_impl as m

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 접미사 배열, LCP
def test_banana_example_from_paper():
    # 논문 §4.1.1: "banana"의 접미사 배열은 (6 4 2 1 5 3) (1부터 센 위치)
    s = np.array([ord(c) for c in "banana"])
    assert (m.suffix_array(s) + 1).tolist() == [6, 4, 2, 1, 5, 3]


@pytest.mark.parametrize("alphabet,seed", [(2, 0), (3, 1), (10, 2), (2, 3), (4, 4)])
def test_suffix_array_and_lcp_match_bruteforce(alphabet, seed):
    rng = np.random.default_rng(seed)
    for _ in range(15):
        s = rng.integers(0, alphabet, size=int(rng.integers(1, 80)))
        sl = s.tolist()
        naive_sa = sorted(range(len(sl)), key=lambda i: sl[i:])
        sa = m.suffix_array(s)
        assert sa.tolist() == naive_sa
        lcp = m.lcp_array(s, sa)
        for r in range(1, len(sl)):
            a, b = sl[naive_sa[r - 1] :], sl[naive_sa[r] :]
            h = 0
            while h < min(len(a), len(b)) and a[h] == b[h]:
                h += 1
            assert lcp[r] == h


def _bruteforce_mask(stream, k, keep_first):
    """모든 길이 k 창을 사전에 넣어 두 번 이상 나온 창이 덮는 위치를 직접 센다."""
    sl = np.asarray(stream).tolist()
    seen = {}
    for p in range(len(sl) - k + 1):
        seen.setdefault(tuple(sl[p : p + k]), []).append(p)
    mask = np.zeros(len(sl), dtype=bool)
    for ps in seen.values():
        if len(ps) > 1:
            for p in ps[1:] if keep_first else ps:
                mask[p : p + k] = True
    return mask


@pytest.mark.parametrize("keep_first", [True, False])
@pytest.mark.parametrize("k", [3, 5, 8])
def test_exact_substr_mask_matches_bruteforce_windows(k, keep_first):
    rng = np.random.default_rng(10 + k)
    docs = [rng.integers(0, 4, size=int(rng.integers(15, 60))) for _ in range(12)]
    docs.append(docs[2].copy())
    stream, _ = m.build_stream(docs, vocab=4)
    assert (m.exact_substr_mask(stream, k, keep_first) == _bruteforce_mask(stream, k, keep_first)).all()


# ---------------------------------------------------------------- 심은 중복 회수
def _planted_docs():
    """서로 겹치지 않는 어휘로 만든 문서에 구간을 심는다(우연한 일치가 없어 정답이 정확히 정해진다)."""
    rng = np.random.default_rng(0)
    V = 5000
    uniq = iter(rng.permutation(V))  # 한 번 쓴 토큰은 다시 쓰지 않는다
    def fresh(n):
        return np.array([next(uniq) for _ in range(n)], dtype=np.int64)
    docs, kind = [], []
    for _ in range(20):
        docs.append(fresh(120)); kind.append("bg")
    docs.append(docs[3].copy()); kind.append("exact_dup")
    phrase50, phrase49 = fresh(50), fresh(49)
    for ph, name in ((phrase50, "b50"), (phrase49, "b49")):
        for _ in range(3):
            docs.append(np.concatenate((fresh(30), ph, fresh(30)))); kind.append(name)
    return docs, kind, V


def test_planted_exact_duplicate_and_threshold():
    docs, kind, V = _planted_docs()
    stream, starts = m.build_stream(docs, V)
    all_mask = m.exact_substr_mask(stream, 50, keep_first=False)
    first_mask = m.exact_substr_mask(stream, 50, keep_first=True)
    seg = lambda mask, i: mask[starts[i] : starts[i] + len(docs[i])]
    # 문서 통째 복사: 원본과 복사본 모두(모든 복사본 판), 복사본만(첫 복사본 남김 판)
    assert seg(all_mask, 3).all() and seg(all_mask, 20).all()
    assert not seg(first_mask, 3).any() and seg(first_mask, 20).all()
    # 길이 50 문구는 세 호스트 모두에서 정확히 그 50토큰이 지워지고, 길이 49는 한 토큰도 지워지지 않는다(k = 50 문턱)
    b50 = [i for i, k in enumerate(kind) if k == "b50"]
    b49 = [i for i, k in enumerate(kind) if k == "b49"]
    for i in b50:
        assert seg(all_mask, i).sum() == 50 and seg(all_mask, i)[30:80].all()
    assert sum(int(seg(all_mask, i).sum()) for i in b49) == 0
    # 첫 복사본 남김: 세 호스트 중 하나는 문구를 그대로 갖는다
    assert sum(int(seg(first_mask, i).sum()) for i in b50) == 100
    # 제거 후 남은 열에는 길이 50 반복이 없다(문서 통째 복사만 있었으므로 새로 생긴 반복도 없다)
    new_docs, _ = m.exact_substr_dedup(docs, V, 50, keep_first=True)
    s2, _ = m.build_stream(new_docs, V)
    assert not m.exact_substr_mask(s2, 50, keep_first=True).any()


def test_match_cannot_cross_document_boundary():
    rng = np.random.default_rng(1)
    a, b = rng.permutation(1000)[:60], rng.permutation(1000)[:60]
    c = np.concatenate((a[-30:], b[:30]))  # a의 끝 30 + b의 앞 30: 이어 붙여도 a, b 어디에도 연속해 있지 않다
    stream, _ = m.build_stream([a, b, c], vocab=1000)
    assert not m.exact_substr_mask(stream, 50, keep_first=False).any()
    assert m.exact_substr_mask(stream, 30, keep_first=False).sum() == 120  # 길이 30에서는 a끝, b앞이 각각 두 번씩 나온다


def test_suffix_array_equals_rolling_hash_oracle_on_zipf_corpus():
    rng = np.random.default_rng(2)
    probs = m.zipf_probs(500)
    docs = [m.random_doc(rng, probs, int(rng.integers(40, 160))) for _ in range(60)]
    docs += [docs[5].copy(), m.substitute(docs[7], 4, rng, 500), np.concatenate((docs[9][:70], docs[11][20:90]))]
    stream, _ = m.build_stream(docs, 500)
    for k in (6, 20, 50):
        for keep_first in (True, False):
            assert (m.exact_substr_mask(stream, k, keep_first) == m.repeated_window_mask_hash(stream, k, keep_first)).all()


# ---------------------------------------------------------------- MinHash
def _pair_with_jaccard(n, c, offset=0):
    """크기 n인 두 집합, 교집합 c, 따라서 Jaccard = c / (2n - c)."""
    a = np.arange(offset, offset + n, dtype=np.uint64)
    b = np.arange(offset + n - c, offset + 2 * n - c, dtype=np.uint64)
    return m._mix(a + np.uint64(1)), m._mix(b + np.uint64(1))


def test_minhash_estimate_is_unbiased_with_binomial_variance():
    a, b = _pair_with_jaccard(60, 45)  # Jaccard 0.6
    s = m.jaccard(np.sort(a), np.sort(b))
    assert s == pytest.approx(0.6)
    H = 9000
    seeds = m.make_seeds(H, seed=7)
    ea = m.minhash_signature(a, seeds)
    eb = m.minhash_signature(b, seeds)
    est = float(np.mean(ea == eb))
    assert abs(est - s) < 3 * math.sqrt(s * (1 - s) / H)  # 불편성: 3 SE 이내
    # 같은 해시 9,000개를 서로소인 블록으로 나눠 분산이 s(1-s)/h를 따르는지 본다
    for h in (25, 100):
        blocks = (ea == eb)[: (H // h) * h].reshape(-1, h).mean(axis=1)
        var = blocks.var(ddof=1)
        ratio = var / (s * (1 - s) / h)
        n_blocks = len(blocks)
        assert 1 - 4 * math.sqrt(2 / (n_blocks - 1)) < ratio < 1 + 4 * math.sqrt(2 / (n_blocks - 1))


def test_minhash_identical_sets_collide_always_and_disjoint_never():
    a, _ = _pair_with_jaccard(50, 0)
    seeds = m.make_seeds(500, 3)
    assert m.minhash_jaccard(m.minhash_signature(a, seeds), m.minhash_signature(a.copy(), seeds)) == 1.0
    a, b = _pair_with_jaccard(50, 0, offset=10**6)
    assert m.minhash_jaccard(m.minhash_signature(a, seeds), m.minhash_signature(b, seeds)) == 0.0


# ---------------------------------------------------------------- LSH S곡선
def test_lsh_formula_values_and_paper_notation():
    # 논문 표기(b = 20, r = 450)의 1 - (1 - s^b)^r 와 같은 수
    for s in (0.3, 0.7, 0.8, 0.9):
        assert m.lsh_prob(s, rows=20, bands=450) == pytest.approx(1 - (1 - s**20) ** 450)
    assert float(m.lsh_prob(0.8)) == pytest.approx(0.99458, abs=2e-5)  # 누락 확률 0.54%
    assert m.lsh_threshold() == pytest.approx(0.73678, abs=1e-5)
    assert float(m.lsh_prob(m.lsh_threshold())) == pytest.approx(1 - 1 / math.e, abs=3e-3)  # 임계값에서 약 0.632
    grid = np.linspace(0.01, 1.0, 100)
    p = m.lsh_prob(grid)
    assert (np.diff(p) >= 0).all() and p[-1] == 1.0 and p[0] < 1e-30
    # 대안 설정(부록 A): 20 x 40, 해시 800. Jaccard 0.9에서 99.4%
    assert float(m.lsh_prob(0.9, 20, 40)) == pytest.approx(0.9944, abs=1e-4)


def _empirical_candidate_rate(n, c, rows, bands, pairs, seed):
    seeds = m.make_seeds(rows * bands, seed)
    hit = 0
    for t in range(pairs):  # 쌍마다 서로 다른 원소 집합(고정 시드, 한 번의 계산)
        a, b = _pair_with_jaccard(n, c, offset=t * 10 * n)
        ka = m.band_keys(m.minhash_signature(a, seeds), rows, bands)
        kb = m.band_keys(m.minhash_signature(b, seeds), rows, bands)
        hit += bool((ka == kb).any())
    return hit / pairs


@pytest.mark.parametrize("n,c,rows,bands,pairs", [(40, 23, 5, 20, 400), (40, 30, 5, 20, 400), (60, 51, 20, 450, 120)])
def test_lsh_empirical_rate_matches_formula(n, c, rows, bands, pairs):
    s = c / (2 * n - c)
    expected = float(m.lsh_prob(s, rows, bands))
    obs = _empirical_candidate_rate(n, c, rows, bands, pairs, seed=11)
    se = math.sqrt(expected * (1 - expected) / pairs)
    assert abs(obs - expected) < 3.5 * se, (s, expected, obs)


# ---------------------------------------------------------------- 편집 유사도, NearDup
def test_edit_distance_known_values():
    assert m.edit_distance(list("kitten"), list("sitting")) == 3
    assert m.edit_similarity(list("kitten"), list("sitting")) == pytest.approx(1 - 3 / 7)
    assert m.edit_similarity([], []) == 1.0 and m.edit_similarity([1, 2], [3, 4]) == 0.0


def test_neardup_clusters_exact_near_partial_and_unrelated():
    rng = np.random.default_rng(4)
    probs = m.zipf_probs(5000)
    docs = [m.random_doc(rng, probs, 200) for _ in range(10)]
    docs.append(docs[1].copy())  # 10: 완전 복사
    docs.append(m.substitute(docs[2], 4, rng, 5000))  # 11: 4개 치환 (Jaccard 약 0.85)
    docs.append(np.concatenate((m.random_doc(rng, probs, 100), docs[3][50:170], m.random_doc(rng, probs, 30))))  # 12: 120토큰만 겹침
    r = m.neardup(docs, seed=5)
    assert r["label"][10] == 1 and r["label"][11] == 2  # 복사본은 앞 번호 문서의 군집
    assert r["label"][12] == 12  # 부분 겹침은 NearDup이 잡지 못한다(Jaccard 약 0.3)
    assert len(r["keep"]) == 11
    # ExactSubstr는 이 부분 겹침을 잡는다
    stream, starts = m.build_stream(docs, 5000)
    mask = m.exact_substr_mask(stream, 50, keep_first=True)
    assert mask[starts[12] : starts[12] + len(docs[12])].sum() >= 100


def test_edit_similarity_gate_is_not_binding_when_jaccard_is_at_least_0_8():
    rng = np.random.default_rng(6)
    probs = m.zipf_probs(5000)
    base = m.random_doc(rng, probs, 250)
    ha = m.ngram_hashes(base, 5)
    for n_sub in range(1, 8):
        d = m.substitute(base, n_sub, rng, 5000)
        j = m.jaccard(ha, m.ngram_hashes(d, 5))
        if j >= 0.8:
            assert m.edit_similarity(base, d) > 0.9
    for blk in (10, 20):  # 연속 블록 교체
        d = base.copy()
        d[100 : 100 + blk] = rng.integers(10**5, 2 * 10**5, size=blk)
        j = m.jaccard(ha, m.ngram_hashes(d, 5))
        if j >= 0.8:
            assert m.edit_similarity(base, d) > 0.9


# ---------------------------------------------------------------- 저장된 실험 결과 점검 (run_checks.py가 만든 results.json)
@pytest.mark.skipif(not (HERE / "results.json").exists(), reason="results.json 없음")
def test_saved_results_consistency():
    R = json.loads((HERE / "results.json").read_text())
    ex = R["s6_exact"]["exact_modes"]
    assert ex["keep_first"]["mismatch_vs_rolling_hash"] == 0 and ex["all_copies"]["mismatch_vs_rolling_hash"] == 0
    tc = R["s6_near"]["total_candidates"]
    assert abs(tc["observed"] - tc["expected"]) < 3 * tc["sd"]
