"""cot_monitorability 주장 검증용 결정적 계산(난수 없음, numpy만).

  A. 그림 1의 정보 흐름 그래프: 층 L, 토큰 T에서 가장 긴 직렬 경로와 "아래층으로 내려가는 흐름"의 도달성
  B. Baker 외 2025 표 1·2의 공동 재현율이 두 해킹의 가중 평균이라는 구조(암시되는 비율)와 구간
  C. 재현율 60% 대 95%의 Wilson 구간 민감도(표본 수가 없어 n을 가정)
  D. 입장문 참고문헌 목록의 근거 종류 집계 (paper/paper.txt를 읽음)

실행: OMP_NUM_THREADS=1 python3 -I analysis/verify_claims.py   (저장소 루트 또는 논문 폴더 어디서든)
결과: analysis/verify_claims_results.json
"""
import json
import re
from math import sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ---------- A. 정보 흐름 그래프 ----------
def build_graph(L, T, sampling):
    """노드 (l, i), l=0..L-1 층, i=0..T-1 위치. 간선:
    (l,i) -> (l+1,j) for j >= i   (인과적 attention: 위치 j의 다음 층은 위치 i<=j의 이번 층 출력을 읽음)
    (L-1,i) -> (0,i+1)            (sampling=True일 때만: 윗층에서 뽑은 토큰이 다음 위치의 입력이 됨)
    """
    n = L * T
    A = np.zeros((n, n), dtype=bool)
    idx = lambda l, i: l * T + i
    for l in range(L - 1):
        for i in range(T):
            for j in range(i, T):
                A[idx(l, i), idx(l + 1, j)] = True
    if sampling:
        for i in range(T - 1):
            A[idx(L - 1, i), idx(0, i + 1)] = True
    return A


def longest_path_nodes(A, L, T):
    """위상 순서(위치 오름차순, 그 안에서 층 오름차순)로 DP. 간선은 항상 (위치, 층) 사전순으로 앞에서 뒤로 간다."""
    order = [l * T + i for i in range(T) for l in range(L)]
    best = {v: 1 for v in order}
    for v in order:
        for u in np.nonzero(A[v])[0]:
            best[u] = max(best[u], best[v] + 1)
    return max(best.values())


def reach(A):
    n = A.shape[0]
    R = A.copy() | np.eye(n, dtype=bool)
    for k in range(n):
        R |= np.outer(R[:, k], R[k, :])
    return R


def part_a():
    out = {"cases": []}
    for L, T in [(2, 4), (4, 6), (6, 8), (12, 16)]:
        no = longest_path_nodes(build_graph(L, T, False), L, T)
        yes = longest_path_nodes(build_graph(L, T, True), L, T)
        out["cases"].append({"L": L, "T": T, "longest_serial_without_sampling": no,
                             "longest_serial_with_sampling": yes, "L_times_T": L * T})
    L, T = 4, 6
    idx = lambda l, i: l * T + i
    viol = {}
    for sampling in (False, True):
        R = reach(build_graph(L, T, sampling))
        down_reachable = 0
        down_pairs = 0
        bad_rule = 0
        for l in range(L):
            for i in range(T):
                for l2 in range(l):  # 더 아래층
                    for j in range(T):
                        down_pairs += 1
                        r = bool(R[idx(l, i), idx(l2, j)])
                        down_reachable += r
                        # 규칙: 샘플링이 있을 때 (l,i)에서 아래층 (l2,j)로 가는 길은 j > i일 때만 있다
                        if r and not (sampling and j > i):
                            bad_rule += 1
        viol["with_sampling" if sampling else "without_sampling"] = {
            "down_pairs": down_pairs, "down_reachable": int(down_reachable), "rule_violations": int(bad_rule)}
    out["downward_flow_L4_T6"] = viol
    return out


# ---------- B. Baker 외 표 1, 2 ----------
def part_b():
    tables = {
        "Table1_action": (40, 80, 60),
        "Table1_cot": (93, 97, 95),
        "Table2_gpt4o_mini": (17, 6, 12),
        "Table2_gpt4o": (93, 97, 95),
    }
    ws = np.linspace(0, 1, 100001)
    res = {}
    for k, (a, b, j) in tables.items():
        # w = exit(0) 비중. 인쇄된 값은 정수로 반올림되어 있으므로 각 값이 ±0.5 안에 있다고 보고 가능한 w를 찾는다.
        ok = np.zeros_like(ws, dtype=bool)
        # 가능한 (a,b,j) 실제 값 격자
        for aa in np.linspace(a - 0.5, a + 0.5, 11):
            for bb in np.linspace(b - 0.5, b + 0.5, 11):
                jj = ws * aa + (1 - ws) * bb
                ok |= (jj >= j - 0.5) & (jj <= j + 0.5)
        lo, hi = float(ws[ok].min()), float(ws[ok].max())
        w_point = (b - j) / (b - a)
        res[k] = {"exit0": a, "skiptest": b, "joint": j, "w_point": round(w_point, 3),
                  "w_feasible": [round(lo, 3), round(hi, 3)]}
    # 같은 학습 실행의 두 모니터는 같은 해킹 집합을 보므로 w가 같아야 한다: 교집합
    inter_lo = max(res["Table1_action"]["w_feasible"][0], res["Table1_cot"]["w_feasible"][0])
    inter_hi = min(res["Table1_action"]["w_feasible"][1], res["Table1_cot"]["w_feasible"][1])
    res["Table1_common_w"] = [inter_lo, inter_hi, bool(inter_lo <= inter_hi)]
    inter_lo2 = max(res["Table2_gpt4o_mini"]["w_feasible"][0], res["Table2_gpt4o"]["w_feasible"][0])
    inter_hi2 = min(res["Table2_gpt4o_mini"]["w_feasible"][1], res["Table2_gpt4o"]["w_feasible"][1])
    res["Table2_common_w"] = [inter_lo2, inter_hi2, bool(inter_lo2 <= inter_hi2)]
    res["Table1_vs_Table2_common_w"] = [max(inter_lo, inter_lo2), min(inter_hi, inter_hi2),
                                         bool(max(inter_lo, inter_lo2) <= min(inter_hi, inter_hi2))]
    res["miss_rate"] = {"action": 1 - 0.60, "cot": 1 - 0.95, "ratio": round((1 - 0.60) / (1 - 0.95), 2)}
    return res


# ---------- C. Wilson 구간 민감도 ----------
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def part_c():
    rows = []
    for n in (10, 20, 30, 50, 100, 500):
        a = wilson(round(0.60 * n), n)
        c = wilson(round(0.95 * n), n)
        rows.append({"n_hacks": n, "action_60": [round(a[0], 3), round(a[1], 3)],
                     "cot_95": [round(c[0], 3), round(c[1], 3)], "intervals_disjoint": bool(a[1] < c[0])})
    return rows


# ---------- D. 참고문헌 근거 종류 ----------
# 종류: peer(학회·저널), arxiv(arXiv 사전 인쇄), report(시스템 카드·기술 보고서), blog(블로그·웹 문서)
REFS = {
    "Amodei 2025": "blog", "Anthropic 2024 (Claude 3.7 card)": "report", "Arcuschin 2025": "arxiv",
    "Arnav 2025": "arxiv", "Baker 2025": "arxiv", "Benton 2024": "arxiv", "Bhatt 2025": "arxiv",
    "Black 2025": "arxiv", "Casper 2023": "peer", "Chen 2025": "arxiv", "Chennabasappa 2025": "arxiv",
    "DeepSeek-AI 2025": "arxiv", "Emmons 2025": "arxiv", "Geiping 2025": "arxiv",
    "Goldowsky-Dill 2025": "blog", "Greenblatt 2024a": "arxiv", "Greenblatt 2024b": "peer", "Hao 2024": "arxiv",
    "Kojima 2022": "peer", "Korbak 2022": "peer", "Lanham 2023": "arxiv", "Lazaridou 2020": "arxiv",
    "Li 2024": "peer", "Lightman 2023": "arxiv", "Lindsey 2025": "blog", "Marks 2025": "arxiv",
    "Meinke 2024": "arxiv", "Meng 2025": "blog", "METR 2024": "blog", "OpenAI 2024 (o1 card)": "report",
    "Phuong 2025": "arxiv", "Reynolds 2021": "arxiv", "Rodriguez 2025": "arxiv", "Roger 2025": "blog",
    "Shah 2025": "report", "Sharkey 2025": "arxiv", "Sharma 2025": "arxiv", "Turpin 2023": "arxiv",
    "Uesato 2022": "arxiv", "US/UK AISI 2024": "report", "Vaswani 2017": "peer", "Wei 2022": "peer",
    "Yang 2025 (Qwen3)": "arxiv",
}


def part_d():
    txt = (ROOT / "paper" / "paper.txt").read_text(encoding="utf-8")
    ref = re.split(r"\n\f?References\s*\n", txt, maxsplit=1)[1]
    # 항목 첫 줄은 0열에서 시작하고 이어지는 줄은 들여쓴다(쪽 번호 줄은 깊게 들여씀)
    starts = [ln for ln in ref.splitlines() if ln and not ln.startswith(" ")]
    n_entries = len(starts)
    flat = re.sub(r"\s+", " ", ref)
    flat = re.sub(r"arxiv\.org/ ?abs/ ?", "arxiv.org/abs/", flat)
    flat = re.sub(r"(\d{4}\.) (\d)", r"\1\2", flat)  # 줄바꿈으로 갈라진 arXiv 번호 복원
    arxiv_ids = sorted(set(re.findall(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", flat)))
    counts = {}
    for v in REFS.values():
        counts[v] = counts.get(v, 0) + 1
    # 본문 인용 위치: 각 절에서 인용된 표 항목(대략). 절 2의 취약성 4항목을 직접 뒷받침하는 인용
    return {"entries_in_reference_list_by_indent": n_entries, "entries_hand_classified": len(REFS),
            "arxiv_ids_in_list": len(arxiv_ids), "counts_by_kind": counts}


def main():
    res = {"A_information_flow": part_a(), "B_baker_tables": part_b(), "C_wilson_sensitivity": part_c(),
           "D_reference_inventory": part_d()}
    (ROOT / "analysis" / "verify_claims_results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
