"""R4: `simple-knn`의 `distCUDA2`가 거리 평균인지 제곱거리 평균인지 소스(정적 읽기)로 확인하고, 3DGS 초기 스케일에 주는 차이를 잰다.

소스: https://gitlab.inria.fr/bkerbl/simple-knn/-/raw/main/simple_knn.cu, spatial.cu (2026-12-28에 받아 `data/simple_knn/`에 둠, gitignore).
CUDA를 실행하지 않는다. 소스의 핵심 줄을 정규식으로 찾아 결과 json에 남기고, 같은 의미의 순수 파이썬 기준 구현(전수 탐색)으로 두 정의의 비를 계산한다.
  - 코드: dists = (best[0] + best[1] + best[2]) / 3, best는 updateKBest에서 **제곱거리** d.x^2 + d.y^2 + d.z^2 로 채움(자기 자신 제외).
  - gaussian_model.py 159-160행: dist2 = clamp_min(distCUDA2(pts), 1e-7); scales = log(sqrt(dist2)).
  - 따라서 초기 스케일 = 최근접 3점까지 거리의 **제곱평균제곱근(RMS)** 이고, 논문 5.1절의 "거리 평균"(산술평균)과는 다르다. RMS >= 평균, 비 RMS/평균 <= sqrt(3).
실행: python r4_simple_knn_static.py -> r4_simple_knn_static_results.json (소스가 없으면 정규식 검사는 건너뛴다)
"""
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE.parent / "data" / "simple_knn"
OUT = HERE / "r4_simple_knn_static_results.json"
res = {"source_url": "https://gitlab.inria.fr/bkerbl/simple-knn/-/raw/main/simple_knn.cu", "checks": {}}

cu = SRC / "simple_knn.cu"
if cu.exists():
    t = cu.read_text()
    res["sha256_simple_knn_cu"] = hashlib.sha256(cu.read_bytes()).hexdigest()
    res["checks"] = {
        "squared_distance_in_updateKBest": bool(re.search(r"float dist = d\.x \* d\.x \+ d\.y \* d\.y \+ d\.z \* d\.z;", t)),
        "mean_of_three_best": bool(re.search(r"dists\[indices\[idx\]\] = \(best\[0\] \+ best\[1\] \+ best\[2\]\) / 3\.0f;", t)),
        "no_sqrt_anywhere": "sqrt" not in t,
        "self_excluded": "if (i == idx)" in t and "continue;" in t,
        "box_prune_uses_squared_distance": bool(re.search(r"return diff\.x \* diff\.x \+ diff\.y \* diff\.y \+ diff\.z \* diff\.z;", t)),
    }
gm = HERE.parent / "repo" / "scene" / "gaussian_model.py"
if gm.exists():
    g = gm.read_text()
    res["checks"]["gaussian_model_sqrt_then_log"] = bool(re.search(r"dist2 = torch\.clamp_min\(distCUDA2\(.*?\), 0\.0000001\)\n\s*scales = torch\.log\(torch\.sqrt\(dist2\)\)", g))


# ---- 두 정의의 비: 결정적 점 집합(무작위 없음), 전수 3-최근접 -------------------------------------
def pts(n, jitter):
    out = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                s = i * 131 + j * 17 + k * 7
                out.append((i + jitter * math.sin(s * 12.9898), j + jitter * math.sin(s * 78.233 + 1), k + jitter * math.sin(s * 37.719 + 2)))
    return out


def knn3(points):
    r = []
    for a, p in enumerate(points):
        d = sorted(sum((p[c] - q[c]) ** 2 for c in range(3)) for b, q in enumerate(points) if b != a)[:3]
        r.append(d)
    return r


res["lattice_jitter"] = {}
for jitter in (0.0, 0.1, 0.3, 0.45):
    d2 = knn3(pts(6, jitter))
    ratios = []
    for d in d2:
        rms = math.sqrt(sum(d) / 3)
        mean = sum(math.sqrt(x) for x in d) / 3
        ratios.append(rms / mean)
    res["lattice_jitter"][str(jitter)] = dict(mean_ratio=sum(ratios) / len(ratios), max_ratio=max(ratios), min_ratio=min(ratios),
                                                log_scale_gap_mean=sum(math.log(r) for r in ratios) / len(ratios))
# 극단 예: 거리 (0, 0, d) -> RMS/평균 = sqrt(3), 거리 (a, a, 2a) -> ...
res["extreme_ratio_one_nonzero"] = math.sqrt(3)
res["example_distances_1_1_2"] = math.sqrt((1 + 1 + 4) / 3) / ((1 + 1 + 2) / 3)
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res["checks"]))
for k, v in res["lattice_jitter"].items():
    print("jitter", k, v)
print("distances (1,1,2): RMS/mean =", res["example_distances_1_1_2"])
