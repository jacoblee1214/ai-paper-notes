"""Twenty2 TTS 블로그의 공개 수치를 다시 계산한다(산술과 순서통계 구간뿐, 시뮬레이션 없음).

실행: python3 -I recompute.py  -> recompute_results.json
입력은 모두 블로그에 적힌 숫자이고, 지리 거리는 대략의 대원 거리 계산이다(광케이블 하한 근사).
"""
import json
import math
from pathlib import Path

from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")
R = {}

# 1. 지표 분해 ---------------------------------------------------------------
ttfb, ttfa, server = 43.0, 216.0, 10.3
R["decomp_1123"] = {
    "ttfa_minus_ttfb": ttfa - ttfb,            # 블로그의 무음 약 173 ms
    "network_plus_overhead": ttfb - server,    # 서버 10.3 ms 제외
    "murf_ttfa": 129.0,
    "gap_to_murf": ttfa - 129.0,
    "share_of_gap_if_trim_half_of_173": 0.5 * (ttfa - ttfb),
    "trim_needed_to_tie_murf_ms": ttfa - 129.0,
    "trim_needed_fraction_of_173": (ttfa - 129.0) / (ttfa - ttfb),
    "ttfa_floor_if_all_quiet_removed": ttfb,   # 하한: 첫 바이트 시점. 실제 첫 음성 계산이 더 든다
}
R["decomp_1116"] = {"ttfb": 74.0, "ttfa": 248.0, "ttfa_minus_ttfb": 248.0 - 74.0, "full_reply": 539.0,
                    "generation_after_first_sound": 539.0 - 248.0}
R["between_days"] = {"ttfb_shift": 74.0 - 43.0, "ttfa_shift": 248.0 - 216.0,
                     "ttfa_shift_rel": (248.0 - 216.0) / 248.0}
R["budget_800ms"] = {"server_chunk_share": 10.3 / 800, "ttfb_share": 43 / 800, "ttfa_share": 216 / 800,
                     "murf_ttfa_share": 129 / 800}

# 2. 지리 하한 ---------------------------------------------------------------
def haversine(a, b):
    r = 6371.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dphi, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))

delhi = (28.61, 77.21)
places = {"Mumbai(ap-south-1)": (19.08, 72.88), "Singapore(asia-southeast1)": (1.35, 103.82),
          "N.Virginia(예시)": (38.9, -77.4), "San Francisco(예시)": (37.77, -122.42)}
FIBER_KM_PER_MS = 299792.458 / 1.47 / 1000  # 굴절률 약 1.47
R["rtt_floor"] = {}
for k, v in places.items():
    d = haversine(delhi, v)
    R["rtt_floor"][k] = {"km": round(d), "rtt_ms_floor": round(2 * d / FIBER_KM_PER_MS, 1)}
R["rtt_floor"]["note"] = "대원 거리와 광섬유 속도(c/1.47)로 낸 물리 하한. 실제 경로는 더 길어 RTT가 더 크다."
R["ttfb_implied_network_ms"] = ttfb - server

# 3. 백분위 표본 크기 ---------------------------------------------------------
def interp_idx(n, q):
    return q * (n - 1)  # 0-기반 선형 보간 위치(numpy 기본, 블로그 "linear interpolation")

def ci_ranks(n, q, conf=0.95):
    """분포 무관 q-분위수 95% 구간의 순위(1-기반, 이항). 상한이 최댓값으로도 안 채워지면 None."""
    a = (1 - conf) / 2
    l = int(stats.binom.ppf(a, n, q))        # P(Bin<l)<=a 가 되도록
    while l > 0 and stats.binom.cdf(l - 1, n, q) > a:
        l -= 1
    l = max(l, 1)
    u = int(stats.binom.ppf(1 - a, n, q)) + 1
    if u > n or stats.binom.cdf(u - 1, n, q) < 1 - a and u >= n:
        u = None if stats.binom.cdf(n - 1, n, q) < 1 - a else n
    return l, u

R["percentile_ci"] = {}
for n in (100, 240, 1000, 3000):
    row = {}
    for q in (0.5, 0.95, 0.99):
        l, u = ci_ranks(n, q)
        # 표본 q-분위수가 가리키는 참 분위 수준의 95% 범위(순서통계 Beta)
        k = math.floor(interp_idx(n, q)) + 1
        lvl_lo, lvl_hi = stats.beta.ppf([0.025, 0.975], k, n - k + 1)
        row[str(q)] = {"interp_pos_0based": round(interp_idx(n, q), 2), "ci_rank_lo": l, "ci_rank_hi": u,
                       "covers_upper": u is not None,
                       "max_covers_prob": round(1 - q ** n, 4),
                       "level_range_95": [round(float(lvl_lo), 4), round(float(lvl_hi), 4)]}
    R["percentile_ci"][str(n)] = row
R["percentile_ci"]["note"] = ("n=100에서 p99는 정렬 98.01번째(0-기반)라 상위 2개 표본의 가중평균이다. "
                              "상한이 없는(null) 칸은 최댓값으로도 95%를 못 채운다.")

# 4. 부하 시험 산술 ------------------------------------------------------------
levels = list(range(32, 1025, 32))
R["load"] = {
    "levels": len(levels), "step": 32, "steady_seconds_per_level": 30,
    "total_steady_seconds": 30 * len(levels),
    "level_below_290": max(l for l in levels if l <= 290), "level_above_290": min(l for l in levels if l > 290),
    "headroom_ms_vs_light_load": 350 - 270, "headroom_rel": (350 - 270) / 270,
    "light_load_minus_comparison_ttfa": 270 - 216,
    "prod_over_capacity": 100 / 290, "capacity_over_prod": 290 / 100,
}
# 수준당 요청 수 = 스트림 수 x 30 / 문장 주기(가정). 주기는 블로그에 없다.
R["load"]["requests_per_level_assumed"] = {
    f"cycle_{c}s": {str(n): round(n * 30 / c) for n in (32, 96, 288, 1024)} for c in (2, 4, 8)}
# 평균 동시 스트림 m, 용량 290 일 때 포아송(M/G/inf) 꼬리. 블로그에 도착 과정이 없어 가정이다.
R["load"]["poisson_tail_P_N_ge_290"] = {str(m): float(stats.poisson.sf(289, m)) for m in (100, 150, 200, 250, 270)}
R["load"]["poisson_tail_P_N_ge_100_for_mean"] = {str(m): float(stats.poisson.sf(99, m)) for m in (50, 70, 80, 90, 100)}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("decomp_1123", "rtt_floor")}, ensure_ascii=False, indent=1))
print(json.dumps(R["percentile_ci"], ensure_ascii=False))
print(json.dumps(R["load"], ensure_ascii=False)[:1500])
