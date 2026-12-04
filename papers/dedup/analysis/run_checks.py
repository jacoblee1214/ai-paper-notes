"""논문 수치 재계산, 식 검산, 합성 말뭉치 실험, 통계 검정을 모두 돌려 results.json에 저장한다.

모델 학습·추론, 데이터셋(C4 등) 다운로드, 공식 코드 실행은 하지 않는다.
네트워크로 받은 것은 저자가 공개한 Wiki-40B 군집 CSV(data/wiki40b_dl/wiki40b.csv, 26 MB 압축, gitignore)뿐이고 없으면 그 절은 건너뛴다.
실행(저장소 루트에서, 메모리 제한과 스레드 1개):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python dedup/analysis/run_checks.py
먼저 extract_fig_bars.py로 fig_bars.json을 만들어 둔다.
"""
import csv
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal_impl as m  # noqa: E402

DATA = HERE.parent / "data"
R = {}  # 결과 모음
T0 = time.time()


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS: bytes, Linux: KB
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def pct(a, b):
    return 100.0 * a / b


# ============================================================ S1. 표 산술
def s1_tables():
    out = {}
    # 표 13 (토큰 수 B, 예시 수 M) 원문 값
    t13 = {
        "C4": dict(tok=(177.3, 173.7, 165.4), ex=(364.87, 350.48, 350.48)),
        "RealNews": dict(tok=(24.7, 22.4, 20.1), ex=(31.16, 28.39, 28.39)),
        "LM1B": dict(tok=(1.0, 0.94, 0.90), ex=(30.30, 29.87, 30.16)),
        "Wiki40B": dict(tok=(2.25, 2.24, 2.19), ex=(2.93, 2.91, 2.93)),
    }
    # 표 2 (NearDup 예시 비율 %): 학습에서 학습과 중복, 학습에서 검증과 중복, 검증에서 학습과 중복
    t2 = {"C4": (3.04, 1.59, 4.60), "RealNews": (13.63, 1.25, 14.35), "LM1B": (4.86, 0.07, 4.92), "Wiki40B": (0.39, 0.26, 0.72)}
    # 표 3 (ExactSubstr 토큰 비율 %)
    t3 = {"C4": (7.18, 0.75, 1.38), "RealNews": (19.4, 2.61, 3.37), "LM1B": (0.76, 0.016, 0.019), "Wiki40B": (2.76, 0.52, 0.67)}
    rows = {}
    for name, v in t13.items():
        o_t, nd_t, es_t = v["tok"]
        o_e, nd_e, es_e = v["ex"]
        # 반올림 폭(유효숫자 마지막 자리의 절반)을 반영한 구간
        def red(o, x, ulp_o, ulp_x):
            lo = 100 * (1 - (x + ulp_x / 2) / (o - ulp_o / 2))
            hi = 100 * (1 - (x - ulp_x / 2) / (o + ulp_o / 2))
            return 100 * (1 - x / o), lo, hi

        ulp_o_t = 0.1 if name != "Wiki40B" else 0.01  # 표 13의 원본 열: 177.3, 24.7, 1.0, 2.25
        ulp_x_t = 0.1 if name in ("C4", "RealNews") else 0.01
        ulp_e = 0.01
        rows[name] = dict(
            tok_removed_neardup=red(o_t, nd_t, ulp_o_t, ulp_x_t),
            tok_removed_exactsubstr=red(o_t, es_t, ulp_o_t, ulp_x_t),
            ex_removed_neardup=red(o_e, nd_e, ulp_e, ulp_e),
            ex_removed_exactsubstr=red(o_e, es_e, ulp_e, ulp_e),
            table3_exactsubstr_train_dup_in_train=t3[name][0],
            table3_plus_valid=t3[name][0] + t3[name][1],
            table2_neardup_train_flagged=t2[name][0],
            table2_flagged_plus_valid_overlap=t2[name][0] + t2[name][1],
        )
    out["table13_vs_2_3"] = rows
    out["avg_tokens_per_example_vs_text"] = {
        k: dict(table13=v["tok"][0] * 1e9 / (v["ex"][0] * 1e6), paper_text={"C4": 486, "RealNews": 793, "LM1B": 32, "Wiki40B": 768}[k]) for k, v in t13.items()
    }
    # 제거된 문서의 평균 길이(예시 비율 대 토큰 비율): NearDup이 지운 문서는 평균보다 짧다
    out["neardup_removed_doc_length_vs_mean"] = {
        k: (v["tok_removed_neardup"][0] / v["ex_removed_neardup"][0]) for k, v in rows.items()
    }
    # 판정: NearDup 제거 예시 비율 <= 표 2의 (학습 내 중복 + 검증과 중복)? (군집당 하나를 남기고, 검증과 겹친 학습 예시는 지움)
    out["neardup_removed_le_flagged_bound"] = {
        k: (v["ex_removed_neardup"][0] <= v["table2_flagged_plus_valid_overlap"] + 1e-9) for k, v in rows.items()
    }
    # 그림 1 (C4 군집 크기 분포) 합
    f1 = {"1": 348320475, "2": 1861744, "3": 292575, "4": 109853, "5": 54984, "6-10": 85567, "11-20": 42723, "21-50": 28446, "51-500": 23094, "501-5000": 2782, "5001+": 280}
    groups = sum(f1.values())
    lower = 2 * 1861744 + 3 * 292575 + 4 * 109853 + 5 * 54984 + 6 * 85567 + 11 * 42723 + 21 * 28446 + 51 * 23094 + 501 * 2782 + 5001 * 280
    out["fig1_c4"] = dict(
        groups=groups,
        table13_neardup_examples=350.48e6,
        groups_minus_table13=groups - 350.48e6,
        docs_in_nonsingleton_lower_bound=lower,
        singletons=f1["1"],
        orig_minus_singletons_frac=(364.87e6 - f1["1"]) / 364.87e6,
        note="그림 1 군집 수 합 350.82M이 표 13의 NearDup 예시 수 350.48M과 0.1%(0.34M) 차이. 군집마다 하나씩 남긴 수와 거의 같음. 차이는 검증 분할이 군집에 섞였기 때문으로 보이나 확인 불가",
    )
    # 학습 단계 수와 시간
    out["training_steps"] = dict(
        orig_steps=152e3, neardup_steps=146e3, batch=4800,
        orig_examples_seen=152e3 * 4800 / 1e6, neardup_examples_seen=146e3 * 4800 / 1e6,
        epochs_orig=152e3 * 4800 / 364.87e6, epochs_neardup=146e3 * 4800 / 350.48e6,
        step_ratio=146e3 / 152e3, example_ratio=350.48 / 364.87, hours_ratio=126 / 131,
        claimed_smaller_pct=3.9,
    )
    # 표 6 에너지: 같은 비율 (TPU 시간당 MWh)로 환산
    ratio = 85.70 / 245760
    out["table6"] = dict(
        mwh_per_tpu_hour_t5_11b=ratio,
        xl_orig_tpu_hours=5.47 * 24 * 128, xl_orig_mwh=16804.70 * ratio,
        xl_neardup_tpu_hours=5.26 * 24 * 128, xl_neardup_mwh=16149.31 * ratio,
        base_mwh=4608 * ratio, inference_mwh=1228.80 * ratio,
        reported=dict(xl_orig=5.86, xl_neardup=5.63, base=1.61, inference=0.43),
        saved_tpu_hours=16804.70 - 16149.31,
        saved_mwh=5.86 - 5.63,
        neardup_dedup_energy_mwh=0.0415,
        saved_over_dedup_energy=(5.86 - 5.63) / 0.0415,
        inference_seq_hours=0.64 * 30,
    )
    return out


def s1b_generation():
    """표 4·12 비율, 표 5 일관성, 그림 2·3·7 읽은 값."""
    out = {}
    t12 = {
        "no_prompt": dict(orig=(1.93, 1.57), nd=(0.19, 0.26), es=(0.14, 0.17)),
        "dup_train_prompt": dict(orig=(35.88, 34.34), nd=(3.34, 3.15), es=(5.71, 4.67)),
        "unique_train_prompt": dict(orig=(0.42, 0.41), nd=(0.42, 0.41), es=(0.22, 0.23)),
        "dup_test_prompt": dict(orig=(16.27, 15.32), nd=(1.61, 1.52), es=(0.34, 0.25)),
        "unique_test_prompt": dict(orig=(0.25, 0.22), nd=(0.21, 0.23), es=(0.03, 0.08)),
    }
    out["table12_ratios"] = {
        k: dict(
            nd_epoch1=v["orig"][0] / v["nd"][0], nd_epoch2=v["orig"][1] / v["nd"][1],
            es_epoch1=v["orig"][0] / v["es"][0], es_epoch2=v["orig"][1] / v["es"][1],
        )
        for k, v in t12.items()
    }
    # 표 4 정밀값(소수 셋째 자리)
    t4 = dict(orig=(1.926, 1.571), nd=(0.189, 0.264), es=(0.138, 0.168))
    out["table4_ratios"] = dict(
        nd_epoch1=t4["orig"][0] / t4["nd"][0], nd_epoch2=t4["orig"][1] / t4["nd"][1],
        es_epoch1=t4["orig"][0] / t4["es"][0], es_epoch2=t4["orig"][1] / t4["es"][1],
        nd_epoch1_to_2_change=t4["nd"][1] / t4["nd"][0] - 1,
    )
    # 두 비율 z 검정: (a) 토큰 독립 가정 n = 100k x 512 = 51.2M (상한), (b) 생성 문장 단위로 뭉쳤다고 보수적으로 n_eff = 100k
    def z2(p1, p2, n):
        p1, p2 = p1 / 100, p2 / 100
        pp = (p1 + p2) / 2
        se = math.sqrt(2 * pp * (1 - pp) / n)
        return (p1 - p2) / se

    tests = {}
    for lab, (a, b) in {
        "orig_vs_nd_e1": (t4["orig"][0], t4["nd"][0]), "orig_vs_es_e1": (t4["orig"][0], t4["es"][0]),
        "nd_vs_es_e1": (t4["nd"][0], t4["es"][0]),
        "orig_vs_nd_e2": (t4["orig"][1], t4["nd"][1]), "orig_vs_es_e2": (t4["orig"][1], t4["es"][1]),
        "nd_vs_es_e2": (t4["nd"][1], t4["es"][1]),
        "nd_e1_vs_e2": (t4["nd"][0], t4["nd"][1]), "es_e1_vs_e2": (t4["es"][0], t4["es"][1]),
        "orig_e1_vs_e2": (t4["orig"][0], t4["orig"][1]),
    }.items():
        tests[lab] = dict(z_tokens=z2(a, b, 51.2e6), z_sequences=z2(a, b, 100e3))
    out["table4_z"] = tests
    # 표 5 일관성: ppl_orig = exp(f ln ppl_dup + (1-f) ln ppl_unique) 에서 f
    t5 = {"Transformer-XL LM1B": (21.77, 10.11, 23.58, 4.92), "GROVER-Base": (15.44, 13.77, 15.73, 14.35), "GROVER-XL": (9.15, 7.68, 9.45, 14.35)}
    o5 = {}
    for k, (o, d, u, f_ex) in t5.items():
        f = (math.log(u) - math.log(o)) / (math.log(u) - math.log(d))
        o5[k] = dict(implied_token_share_dup=f, table2_valid_example_share=f_ex)
    out["table5_implied_dup_share"] = o5
    # 그림 2·3·7에서 읽은 값
    fb = json.loads((HERE / "fig_bars.json").read_text())
    out["fig_bars"] = fb
    xl, base_med, base_rng = fb["fig2_xl_perplexity"], fb["fig7a_base_median"], fb["fig7a_base_seed_range"]
    rel = {}
    for ds in xl:
        o = xl[ds]["Original"]
        rel[ds] = dict(
            xl_nd_vs_orig_pct=100 * (xl[ds]["NearDup"] / o - 1),
            xl_es_vs_orig_pct=100 * (xl[ds]["ExactSubstr"] / o - 1),
            base_nd_vs_orig_pct=100 * (base_med[ds]["NearDup"] / base_med[ds]["Original"] - 1),
            base_es_vs_orig_pct=100 * (base_med[ds]["ExactSubstr"] / base_med[ds]["Original"] - 1),
        )
    out["perplexity_relative_change"] = rel
    # 기본 모델 시드 변동: 범위 R = max - min, 정규 가정에서 n = 3의 기대 범위 = 1.693 sigma
    sig = {}
    tcrit = stats.t.ppf(0.975, df=6)
    for ds in base_rng:
        rs = {tr: base_rng[ds][tr][1] - base_rng[ds][tr][0] for tr in base_rng[ds]}
        sigma = math.sqrt(np.mean([(r / 1.693) ** 2 for r in rs.values()]))  # 합동 sigma (자유도 약 6)
        se_diff = sigma * math.sqrt(2 / 3)
        d = {}
        for a, b in (("Original", "NearDup"), ("Original", "ExactSubstr"), ("NearDup", "ExactSubstr")):
            diff = base_med[ds][b] - base_med[ds][a]
            d[f"{b}-{a}"] = dict(diff=diff, t=diff / se_diff, significant_t6=abs(diff / se_diff) > tcrit)
        sig[ds] = dict(ranges=rs, pooled_sigma=sigma, se_diff=se_diff, diffs=d)
    out["base_seed_variation"] = sig
    out["t_crit_6df"] = tcrit
    # C4 Duplicates 부분집합: 원본 모델이 외운 이득(복잡도 배수)
    out["c4_dup_subset_ratio_xl"] = dict(nd_over_orig=xl["C4 Duplicates"]["NearDup"] / xl["C4 Duplicates"]["Original"],
                                         es_over_orig=xl["C4 Duplicates"]["ExactSubstr"] / xl["C4 Duplicates"]["Original"])
    # 원본 모델에서 C4 Original = exp(f ln dup + (1-f) ln unique)의 f (검증 중복 비율 4.6%와 비교)
    o, d, u = xl["C4 Original"]["Original"], xl["C4 Duplicates"]["Original"], xl["C4 Unique"]["Original"]
    out["c4_implied_dup_share_xl_orig_model"] = (math.log(u) - math.log(o)) / (math.log(u) - math.log(d))
    return out


# ============================================================ S2. Wiki-40B 군집 CSV
def s2_wiki_csv():
    path = DATA / "wiki40b_dl" / "wiki40b.csv"
    if not path.exists():
        return {"skipped": "data/wiki40b_dl/wiki40b.csv 없음"}
    keep, cl = [], []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            keep.append(int(row[1]))
            cl.append(int(row[2]))
    keep = np.array(keep, dtype=np.int8)
    cl = np.array(cl, dtype=np.int64)
    u, c = np.unique(cl, return_counts=True)
    n = len(cl)
    size_count = {}
    for s in (1, 2, 3, 4, 5):
        size_count[str(s)] = int((c == s).sum())
    # 그림 8(Wiki40B) 구간: [6,10) [11,20) [21,50) [51,500) [501,5000) 를 두 가지로 읽는다
    half_open = dict(zip(["6-9", "10-19", "20-49", "50-499", "500-4999"],
                         [int(((c >= lo) & (c <= hi)).sum()) for lo, hi in [(6, 9), (10, 19), (20, 49), (50, 499), (500, 4999)]]))
    fig8 = {"1": 3228888, "2": 3557, "3": 833, "4": 399, "5": 245, "[6,10)": 391, "[11,20)": 163, "[21,50)": 60, "[51,500)": 24, "[501,5000)": 1}
    closed = {
        "[6,10)": int(((c >= 6) & (c <= 9)).sum()), "[11,20)": int(((c >= 11) & (c <= 19)).sum()),
        "[21,50)": int(((c >= 21) & (c <= 49)).sum()), "[51,500)": int(((c >= 51) & (c <= 499)).sum()),
        "[501,5000)": int(((c >= 501) & (c <= 4999)).sum()),
    }
    omitted = {"size10": int((c == 10).sum()), "size20": int((c == 20).sum()), "size50": int((c == 50).sum()), "size500": int((c == 500).sum())}
    # 군집(크기>=2)마다 keep=1이 몇 개인가
    idx = np.searchsorted(u, cl)
    kc = np.bincount(idx, weights=keep)
    multi = c >= 2
    return dict(
        rows=n, clusters=len(u), keep0=int((keep == 0).sum()), keep0_frac=float((keep == 0).mean()),
        nonsingleton_clusters=int(multi.sum()), docs_in_nonsingleton=int(c[multi].sum()),
        nonsingleton_clusters_with_any_keep=int((kc[multi] > 0).sum()),
        size_count_1_to_5=size_count, fig8_paper=fig8, fig8_recomputed_halfopen=closed, sizes_not_in_any_fig8_bin=omitted,
        max_cluster=int(c.max()), half_open_all=half_open,
    )


# ============================================================ S3. 식 검산
def s3_formulas():
    out = {}
    rows, bands = 20, 450
    grid = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.7368, 0.75, 0.8, 0.85, 0.9, 0.95]
    out["s_curve_main"] = {str(s): float(m.lsh_prob(s, rows, bands)) for s in grid}
    out["threshold_main"] = m.lsh_threshold(rows, bands)
    out["prob_at_threshold"] = float(m.lsh_prob(m.lsh_threshold(rows, bands), rows, bands))
    out["miss_at_0_8"] = float(1 - m.lsh_prob(0.8, rows, bands))
    out["miss_at_0_85"] = float(1 - m.lsh_prob(0.85, rows, bands))
    out["miss_at_0_9"] = float(1 - m.lsh_prob(0.9, rows, bands))
    out["false_candidate_at"] = {str(s): float(m.lsh_prob(s, rows, bands)) for s in (0.3, 0.4, 0.5, 0.6, 0.7)}
    # 후보 확률이 0.5 / 0.9 / 0.99가 되는 Jaccard
    def inv(p):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if m.lsh_prob(mid, rows, bands) < p:
                lo = mid
            else:
                hi = mid
        return lo

    out["jaccard_for_prob"] = {"0.5": inv(0.5), "0.9": inv(0.9), "0.99": inv(0.99), "0.01": inv(0.01)}
    # 대안 설정(부록 A): 문서 쌍 Jaccard >= 0.9, 해시 800 = 20 rows x 40 bands
    out["alt_config"] = dict(
        rows=20, bands=40, hashes=800, threshold=m.lsh_threshold(20, 40),
        prob={str(s): float(m.lsh_prob(s, 20, 40)) for s in (0.8, 0.85, 0.9, 0.95)},
    )
    # 해시 수와 논문의 k 일치
    out["hash_counts"] = dict(main=20 * 450, alt=20 * 40)
    # 5-gram 집합에서 흩어진 치환 비율 p와 Jaccard, 편집 유사도의 관계(닫힌 식 근사): 치환 하나가 5-gram 5개를 망침
    rel = []
    for p in (0.005, 0.01, 0.0233, 0.0433, 0.077, 0.1, 0.2):
        q = (1 - p) ** 5
        rel.append(dict(p=p, jaccard_approx=q / (2 - q), edit_similarity=1 - p))
    out["scattered_sub_relation"] = rel
    out["scattered_p_for_jaccard_0_8"] = 1 - (2 * 0.8 / 1.8) ** 0.2
    # 한 곳을 통째로 바꾼 블록 편집(길이 m, 문서 길이 L): 겹치는 5-gram 수 (L-4-(m+4))... 정확 식은 코드로 측정(아래 s4)
    # ExactSubstr: 치환이 iid 확률 p로 흩어졌을 때 길이 k 이상의 깨끗한 구간에 든 토큰 비율 q^k (1 + (k-1) p)
    def cover(p, k=50):
        q = 1 - p
        return q**k * (1 + (k - 1) * p)

    out["exact_cover_formula"] = {str(p): cover(p) for p in (0.005, 0.01, 0.02, 0.04, 0.08)}
    return out


# ============================================================ S4. 논문 표의 실제 문서 쌍 (표 1, 표 8)
PAIRS = {
    "표 1 C4": (
        'Affordable and convenient holiday flights take off from your departure country, "Canada". From May 2019 to October 2019, Condor flights to your dream destination will be roughly 6 a week! Book your Halifax (YHZ) - Basel (BSL) flight now, and look forward to your "Switzerland" destination!',
        'Affordable and convenient holiday flights take off from your departure country, "USA". From April 2019 to October 2019, Condor flights to your dream destination will be roughly 7 a week! Book your Maui Kahului (OGG) - Dubrovnik (DBV) flight now, and look forward to your "Croatia" destination!',
    ),
    "표 1 LM1B": (
        "I left for California in 1979 and tracked Cleveland 's changes on trips back to visit my sisters .",
        "I left for California in 1979 , and tracked Cleveland 's changes on trips back to visit my sisters .",
    ),
    "표 8-1 리뷰 대기": (
        "Due to high demand, we have yet to critique this request. That said, we assure that the review will be produced in due time by our dilligent and unwavering staff in a professional manner. This site is highly regarded amongst its peers in terms of speed and reliability, so feel free to check us out!",
        "Due to a heavy overflow, we have not been able to critique this request. That said, we assure that the review will be produced in due time by our dilligent and unshakable staff in a professional manner. This site is highly regarded amongst its peers in terms of efficiency and reliability, so feel free to visit!",
    ),
    "표 8-2 주차": (
        "Need Pop Tacos parking? You can reserve parking near Pop Tacos with SpotHero. Find low rates without parking coupons by booking a guaranteed spot online. Avoid circling, getting ticketed or running out to feed your meter. Search our parking map, compare parking rates and reserve a discounted parking spot today. Happy parking, and enjoy your meal at Pop Tacos!",
        "Il Sole parking. Reserve parking near Il Sole in NYC.\nYou can reserve parking near Il Sole with SpotHero. Find low rates without parking coupons by booking a guaranteed spot online. Avoid circling, getting ticketed or running out to feed your meter. Search our parking map, compare parking rates and reserve a discounted parking spot today. Happy parking, and enjoy your meal at Il Sole!",
    ),
    "표 8-3 음반": (
        'This item was available on Vinyl 7" but is now sold out on all formats, sorry. Take a look at what else we have in by Jumbo, check out some related artists, head over to our new releases or knock yourself out reading our latest music news & album reviews.\n2nd single edn of 550.',
        "This item was available on CD but is now sold out on all formats, sorry. Take a look at what else we have in by Sirconical, Misty Dixon, Various, check out some related artists, head over to our new releases or knock yourself out reading our latest music news & album reviews.\nTwisted Nerve comp mini album.",
    ),
    "표 8-4 넷플릭스": (
        'Here is all the information you need about "No One Killed Jessica" on American Netflix. Details include the date it was added to Netflix in the USA, any known expiry dates and new episodes/seasons, the ratings and cast etc. So scroll down for more information or share the link on social media to let your friends know what you\'re watching.',
        'Here is all the information you need about "A Land Imagined" on Netflix in the UK. Details include the date it was added to UK Netflix, any known expiry dates and new episodes/seasons, the ratings and cast etc. So scroll down for more information or share the link on social media to let your friends know what you\'re watching.',
    ),
    "표 8-5 수학 퀴즈": (
        "8 + 8 = Solve this simple math problem and enter the result. E.g. for 1+3, enter 4.",
        "Math question * 7 + 1 = Solve this simple math problem and enter the result. E.g. for 1+3, enter 4.",
    ),
    "표 8-6 병원": (
        "Long Island College Hospital is committed to providing outstanding patient care in the Brooklyn, NY area, but before you commit to Long Island College Hospital for a Endometrial Ablation make sure you compare and shop other medical facilities. It may save you hundreds (in some cases thousands) of dollars. View a Endometrial Ablation cost comparison for Brooklyn and Request a Free Quote before you make a decision.",
        "Morristown Memorial Hospital is committed to providing outstanding patient care in the Morristown, NJ area, but before you commit to Morristown Memorial Hospital for a Breast Ultrasound make sure you compare and shop other medical facilities. It may save you hundreds (in some cases thousands) of dollars. View a Breast Ultrasound cost comparison for Morristown and Request a Free Quote before you make a decision.",
    ),
}


def s4_paper_pairs():
    out = {}
    for name, (a, b) in PAIRS.items():
        ta, tb = a.split(), b.split()  # 공백 토큰(부록 A: "documents are first space tokenized")
        ids = {}
        ia = np.array([ids.setdefault(t, len(ids)) for t in ta])
        ib = np.array([ids.setdefault(t, len(ids)) for t in tb])
        ha, hb = m.ngram_hashes(ia, 5), m.ngram_hashes(ib, 5)
        j = m.jaccard(ha, hb)
        out[name] = dict(
            tokens=(len(ta), len(tb)), shingles=(len(ha), len(hb)), jaccard_5gram=j,
            edit_similarity_tokens=m.edit_similarity(ia, ib),
            edit_similarity_chars=m.edit_similarity(list(a), list(b)),
            lsh_candidate_prob=float(m.lsh_prob(j, 20, 450)),
        )
    return out


# ============================================================ S5. 접미사 배열 자원 산술
def s5_resources():
    out = {}
    c4_tok, wiki_tok = 177.3e9, 2.25e9
    for name, tok in (("C4", c4_tok), ("Wiki40B", wiki_tok)):
        nbytes = 2 * tok  # 공식 코드의 --tokenize: 토큰당 uint16 2바이트
        width = math.ceil(math.log2(nbytes) / 8)  # 코드가 고르는 포인터 폭(바이트)
        out[name] = dict(
            tokens=tok, bytes_2B_per_token=nbytes, pointer_bytes=width,
            sa_bytes_paper_8B_per_token=8 * tok, sa_bytes_code_one_pointer_per_byte=width * nbytes,
            sa_bytes_code_per_token=width * 2,
        )
    out["paper_reported"] = dict(c4_sa_tb=1.5, c4_hours_wall=12, c4_cpu_hours=1000, wiki_minutes=2.3, wiki_cpu_hours=2.1, wiki_gb=4, c4_gb=350)
    sz = 350 / 4
    out["scaling"] = dict(
        size_ratio=sz, cpu_hours_ratio=1000 / 2.1,
        n_log_n_ratio=(c4_tok * 2 * math.log2(c4_tok * 2)) / (wiki_tok * 2 * math.log2(wiki_tok * 2)),
        cpu_hours_per_gb_c4=1000 / 350, cpu_hours_per_gb_wiki=2.1 / 4,
    )
    # 학습 계산량 대비 (가정: 코어당 유효 1e10 FLOP/s)
    n_params, tokens_seen = 1.5e9, 2 * c4_tok
    train_flops = 6 * n_params * tokens_seen
    out["compute_vs_training"] = dict(
        train_flops_6ND=train_flops,
        saved_exactsubstr_if_token_budget=train_flops * (1 - 165.4 / 177.3),
        saved_neardup_if_token_budget=train_flops * (1 - 173.7 / 177.3),
        dedup_cpu_flops_assumed_1e10_per_core=1000 * 3600 * 1e10,
        ratio=1000 * 3600 * 1e10 / (train_flops * (1 - 165.4 / 177.3)),
        note="가정: 코어당 1e10 FLOP/s. 논문의 ExactSubstr 학습은 예시 수가 같아 같은 스텝(152K)으로 돌렸으므로 시간 절감은 없었음(표 6에서 XL-Original과 XL-ExactSubstr가 한 열)",
    )
    return out


# ============================================================ S6. 합성 말뭉치 실험
def build_exact_corpus(seed=0, bg_n=4500, vocab=20000):
    rng = np.random.default_rng(seed)
    probs = m.zipf_probs(vocab)
    docs, meta = [], []
    bg = [m.random_doc(rng, probs, int(rng.integers(130, 420))) for _ in range(bg_n)]
    for d in bg:
        docs.append(d)
        meta.append(dict(kind="bg", span=None))
    for src in rng.choice(bg_n, 150, replace=False):
        docs.append(bg[src].copy())
        meta.append(dict(kind="exact_dup", span=(0, len(bg[src]))))
    for _ in range(150):
        src = bg[int(rng.integers(bg_n))]
        a = int(rng.integers(0, len(src) - 120))
        chunk = src[a : a + 120]
        host = m.random_doc(rng, probs, 250)
        off = int(rng.integers(0, 130))
        docs.append(np.concatenate((host[:off], chunk, host[off:])))
        meta.append(dict(kind="partial120", span=(off, off + 120)))
    for L in (20, 40, 49, 50, 51, 80):
        phrase = m.random_doc(rng, probs, L)
        for _ in range(60):
            host = m.random_doc(rng, probs, 250)
            off = int(rng.integers(0, 250))
            docs.append(np.concatenate((host[:off], phrase, host[off:])))
            meta.append(dict(kind=f"boiler{L}", span=(off, off + L)))
    for p in (0.005, 0.01, 0.02, 0.04, 0.08):
        for _ in range(60):
            src = bg[int(rng.integers(bg_n))]
            docs.append(m.substitute(src, int(round(p * len(src))), rng, vocab))
            meta.append(dict(kind=f"near{p}", span=(0, len(src))))
    perm = rng.permutation(len(docs))
    return [docs[i] for i in perm], [meta[i] for i in perm], vocab


def s6_exact():
    out = {}
    t = time.time()
    docs, meta, vocab = build_exact_corpus()
    stream, starts = m.build_stream(docs, vocab)
    out["corpus"] = dict(docs=len(docs), tokens=int(sum(len(d) for d in docs)), stream_len=int(len(stream)), megabytes_2B_per_token=2 * len(stream) / 1e6,
                         build_s=time.time() - t)
    k = 50
    t = time.time()
    sa = m.suffix_array(stream)
    out["sa_seconds"] = time.time() - t
    t = time.time()
    lcp = m.lcp_array(stream, sa)
    out["lcp_seconds"] = time.time() - t
    out["max_lcp"] = int(lcp.max())
    out["rss_mb_after_sa_lcp"] = rss_mb()
    # 두 방식의 마스크
    res = {}
    for keep_first in (True, False):
        t = time.time()
        mask = m.exact_substr_mask(stream, k, keep_first)
        el = time.time() - t
        oracle = m.repeated_window_mask_hash(stream, k, keep_first)
        res["keep_first" if keep_first else "all_copies"] = dict(
            removed_tokens=int(mask.sum()), removed_frac=float(mask.mean()), mismatch_vs_rolling_hash=int((mask != oracle).sum()), seconds=el,
        )
        if not keep_first:
            all_mask = mask
        else:
            first_mask = mask
    out["exact_modes"] = res
    # 범주별 회수율: 심은 구간이 지워진 비율 (모든 복사본을 지우는 판 기준이라 순서에 무관)
    cats = {}
    for i, (st, d, mt) in enumerate(zip(starts, docs, meta)):
        if mt["span"] is None:
            continue
        a, b = mt["span"]
        seg_all = all_mask[st + a : st + b]
        seg_first = first_mask[st + a : st + b]
        c = cats.setdefault(mt["kind"], dict(n=0, tokens=0, removed_all=0, removed_first=0))
        c["n"] += 1
        c["tokens"] += b - a
        c["removed_all"] += int(seg_all.sum())
        c["removed_first"] += int(seg_first.sum())
    for kk, c in cats.items():
        c["recall_all"] = c["removed_all"] / c["tokens"]
        c["recall_keep_first"] = c["removed_first"] / c["tokens"]
        if kk.startswith("near"):
            p = float(kk[4:])
            q = 1 - p
            c["formula_cover_iid"] = q**k * (1 + (k - 1) * p)
    # 문서 길이가 유한한 경우의 기댓값(문서 경계는 구분자라 깨끗한 구간을 끊는다): iid 치환 확률 p = m / L
    def cover_finite(L, p, k=50):
        q = 1 - p
        tot = 0.0
        for ell in range(k, L):
            tot += ell * q**ell * ((L - ell - 1) * p * p + 2 * p)
        tot += L * q**L
        return tot

    for kk, c in cats.items():
        if kk.startswith("near"):
            p = float(kk[4:])
            exp_tok = 0.0
            for d, mt in zip(docs, meta):
                if mt["kind"] == kk:
                    L = len(d)
                    exp_tok += cover_finite(L, round(p * L) / L)
            c["formula_cover_finite_doc"] = exp_tok / c["tokens"]
    planted_removed = sum(c["removed_all"] for c in cats.values())
    out["by_category"] = cats
    # 배경 문서(심지 않은 것)에서 지워진 토큰(모든 복사본 판): 원본이 복사본의 짝이라 지워지는 것을 센다
    bg_removed = 0
    bg_tokens = 0
    orig_pairs = 0
    for st, d, mt in zip(starts, docs, meta):
        if mt["kind"] == "bg":
            bg_tokens += len(d)
            bg_removed += int(all_mask[st : st + len(d)].sum())
    out["bg_removed_all_mode"] = dict(tokens=bg_tokens, removed=bg_removed)
    out["removed_total_all_mode"] = int(all_mask.sum())
    out["removed_not_in_planted_or_bg"] = int(all_mask.sum()) - planted_removed - bg_removed  # 호스트 문서의 심지 않은 부분
    # 임계값 k에 따른 제거 비율(문턱 그림: 그림 5의 합성판)
    thr = {}
    for kk in (5, 10, 20, 30, 40, 49, 50, 51, 60, 80, 120):
        thr[str(kk)] = float(m.exact_substr_mask(stream, kk, False).mean())
    out["removed_frac_by_k_all_mode"] = thr
    # 제거 후 다시 돌려 남은 중복(공식 README: 두 번 돌린다)
    new_docs, _ = m.exact_substr_dedup(docs, vocab, k=k, keep_first=True)
    s2, _ = m.build_stream(new_docs, vocab)
    again = m.exact_substr_mask(s2, k, True)
    out["second_pass_keep_first"] = dict(tokens_after_first=int(sum(len(d) for d in new_docs)), new_removed_second_pass=int(again.sum()))
    new_docs_all, _ = m.exact_substr_dedup(docs, vocab, k=k, keep_first=False)
    s3, _ = m.build_stream(new_docs_all, vocab)
    out["second_pass_all_copies"] = dict(tokens_after_first=int(sum(len(d) for d in new_docs_all)),
                                        new_removed_second_pass=int(m.exact_substr_mask(s3, k, False).sum()))
    out["total_seconds"] = time.time() - t
    out["rss_mb"] = rss_mb()
    return out


def build_near_corpus(seed=1, vocab=20000):
    rng = np.random.default_rng(seed)
    probs = m.zipf_probs(vocab)
    bg = [m.random_doc(rng, probs, int(rng.integers(150, 300))) for _ in range(250)]
    docs, meta = list(bg), [dict(kind="bg")] * len(bg)
    meta = [dict(kind="bg") for _ in bg]
    for target in (0.5, 0.6, 0.7, 0.75, 0.85, 0.9, 0.95):
        q = 2 * target / (1 + target)
        p = 1 - q ** 0.2
        for _ in range(12):
            si = int(rng.integers(len(bg)))
            docs.append(m.substitute(bg[si], int(round(p * len(bg[si]))), rng, vocab))
            meta.append(dict(kind="near", src=si, target=target))
    for si in rng.choice(len(bg), 20, replace=False):
        docs.append(bg[int(si)].copy())
        meta.append(dict(kind="exact", src=int(si), target=1.0))
    for _ in range(15):
        si = int(rng.integers(len(bg)))
        a = int(rng.integers(0, len(bg[si]) - 120))
        host = m.random_doc(rng, probs, 250)
        off = int(rng.integers(0, 130))
        docs.append(np.concatenate((host[:off], bg[si][a : a + 120], host[off:])))
        meta.append(dict(kind="partial", src=si, target=None))
    return docs, meta, vocab


def s6_near():
    out = {}
    docs, meta, vocab = build_near_corpus()
    out["corpus"] = dict(docs=len(docs), tokens=int(sum(len(d) for d in docs)))
    t = time.time()
    sh = [m.ngram_hashes(d, 5) for d in docs]
    cand = m.lsh_candidates(sh, 20, 450, seed=0)
    out["lsh_seconds"] = time.time() - t
    out["n_candidates"] = len(cand)
    ver_app = m.neardup_verify(docs, sh, cand, jaccard_min=0.8, edit_min=0.8)
    ver_main = m.neardup_verify(docs, sh, cand, jaccard_min=0.0, edit_min=0.8)
    planted = [(i, mt["src"]) for i, mt in enumerate(meta) if mt["kind"] in ("near", "exact")]
    rows = []
    for i, src in planted:
        j = m.jaccard(sh[i], sh[src])
        e = m.edit_similarity(docs[i], docs[src])
        key = (min(i, src), max(i, src))
        rows.append(dict(i=i, src=src, kind=meta[i]["kind"], target=meta[i]["target"], jaccard=j, edit_sim=e,
                         p_lsh=float(m.lsh_prob(j, 20, 450)), candidate=key in cand,
                         verified_appendixA=key in ver_app["verified"], verified_main_text=key in ver_main["verified"]))
    out["planted_pairs"] = rows
    # 구간별: 예측 후보 수(확률의 합) 대 관측 후보 수
    bins = [(0.0, 0.6), (0.6, 0.7), (0.7, 0.75), (0.75, 0.8), (0.8, 0.9), (0.9, 1.01)]
    tab = []
    for lo, hi in bins:
        sel = [r for r in rows if lo <= r["jaccard"] < hi]
        if not sel:
            continue
        exp = sum(r["p_lsh"] for r in sel)
        var = sum(r["p_lsh"] * (1 - r["p_lsh"]) for r in sel)
        tab.append(dict(lo=lo, hi=hi, n=len(sel), expected_candidates=exp, sd=math.sqrt(var),
                        observed_candidates=sum(r["candidate"] for r in sel),
                        verified_appendixA=sum(r["verified_appendixA"] for r in sel),
                        verified_main_text=sum(r["verified_main_text"] for r in sel),
                        mean_edit_sim=float(np.mean([r["edit_sim"] for r in sel])),
                        min_edit_sim=float(np.min([r["edit_sim"] for r in sel]))))
    out["by_jaccard_bin"] = tab
    tot_exp = sum(r["p_lsh"] for r in rows)
    tot_sd = math.sqrt(sum(r["p_lsh"] * (1 - r["p_lsh"]) for r in rows))
    tot_obs = sum(r["candidate"] for r in rows)
    out["total_candidates"] = dict(expected=tot_exp, sd=tot_sd, observed=tot_obs, z=(tot_obs - tot_exp) / tot_sd if tot_sd else 0.0)
    # 심지 않은 쌍(배경 x 배경 등) 중 후보로 잡힌 수, 부분 겹침 문서의 후보 여부
    planted_keys = {(min(i, s), max(i, s)) for i, s in planted}
    nonplanted_cands = [c for c in cand if c not in planted_keys]
    out["nonplanted_candidates"] = len(nonplanted_cands)
    srcs = {i: mt.get("src") for i, mt in enumerate(meta)}
    def sibling(c):  # 같은 원본 문서의 복사본끼리(또는 원본과 다른 복사본)인 쌍
        a, b = c
        return (srcs[a] is not None and srcs[a] == srcs[b]) or srcs[a] == b or srcs[b] == a
    out["nonplanted_candidates_that_are_siblings"] = sum(sibling(c) for c in nonplanted_cands)
    part = [(i, mt["src"]) for i, mt in enumerate(meta) if mt["kind"] == "partial"]
    out["partial_overlap"] = dict(n=len(part), jaccard=[m.jaccard(sh[i], sh[s]) for i, s in part][:5],
                                  candidates=sum((min(i, s), max(i, s)) in cand for i, s in part))
    out["cluster_sizes_appendixA"] = dict(
        docs=len(docs), kept=len(ver_app["keep"]), removed=len(docs) - len(ver_app["keep"]))
    out["cluster_sizes_main_text"] = dict(kept=len(ver_main["keep"]), removed=len(docs) - len(ver_main["keep"]))
    # 같은 말뭉치를 ExactSubstr(k=50, 모든 복사본)에 넣었을 때 near 범주의 회수율
    nd_ids = [i for i, mt in enumerate(meta) if mt["kind"] in ("near", "exact", "partial")]
    stream, starts = m.build_stream(docs, vocab)
    mask = m.exact_substr_mask(stream, 50, False)
    ex = {}
    for kind, sel in (("near", lambda mt: mt["kind"] == "near"), ("exact", lambda mt: mt["kind"] == "exact"), ("partial", lambda mt: mt["kind"] == "partial")):
        tok = rem = 0
        for i, mt in enumerate(meta):
            if sel(mt):
                tok += len(docs[i])
                rem += int(mask[starts[i] : starts[i] + len(docs[i])].sum())
        ex[kind] = dict(tokens=tok, removed_frac=rem / tok)
    by_t = {}
    for i, mt in enumerate(meta):
        if mt["kind"] == "near":
            c = by_t.setdefault(str(mt["target"]), [0, 0])
            c[0] += len(docs[i])
            c[1] += int(mask[starts[i] : starts[i] + len(docs[i])].sum())
    ex["near_by_target_jaccard"] = {k: v[1] / v[0] for k, v in by_t.items()}
    out["exactsubstr_on_same_corpus"] = ex
    out["rss_mb"] = rss_mb()
    return out


# ============================================================ S7. 블록 편집 대 흩어진 치환 (편집 유사도 검사가 하는 일)
def s7_edit_vs_jaccard():
    rng = np.random.default_rng(5)
    probs = m.zipf_probs(20000)
    L = 250
    base = m.random_doc(rng, probs, L)
    ha = m.ngram_hashes(base, 5)
    rows = []
    for n_sub in (3, 6, 10, 20, 40, 60):  # 흩어진 치환
        d = m.substitute(base, n_sub, rng, 20000)
        rows.append(dict(kind="scattered", edits=n_sub, jaccard=m.jaccard(ha, m.ngram_hashes(d, 5)), edit_sim=m.edit_similarity(base, d)))
    for blk in (10, 20, 30, 50, 75):  # 연속한 블록을 새 토큰으로 교체
        d = base.copy()
        a = 100
        d[a : a + blk] = rng.integers(0, 20000, size=blk) + 20000
        rows.append(dict(kind="block", edits=blk, jaccard=m.jaccard(ha, m.ngram_hashes(d, 5)), edit_sim=m.edit_similarity(base, d)))
    return rows


def main():
    R["s1_tables"] = s1_tables()
    R["s1b_generation"] = s1b_generation()
    R["s2_wiki_csv"] = s2_wiki_csv()
    R["s3_formulas"] = s3_formulas()
    R["s4_paper_pairs"] = s4_paper_pairs()
    R["s5_resources"] = s5_resources()
    R["s7_edit_vs_jaccard"] = s7_edit_vs_jaccard()
    print("S1-S5,S7 done", round(time.time() - T0, 1), "s, peak RSS", round(rss_mb()), "MB", flush=True)
    R["s6_exact"] = s6_exact()
    print("exact done", round(time.time() - T0, 1), "s, peak RSS", round(rss_mb()), "MB", flush=True)
    R["s6_near"] = s6_near()
    R["total_seconds"] = time.time() - T0
    R["peak_rss_mb"] = rss_mb()
    (HERE / "results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("done", round(time.time() - T0, 1), "s, peak RSS", round(rss_mb()), "MB")


if __name__ == "__main__":
    main()
