"""PDB 정밀도·재현율(논문 식 1-3, 부록 C 알고리즘)을 작은 예시로 직접 계산해 보는 순수 파이썬 토이.

공식 평가 코드(repo/src/evaluator.py)의 규칙을 줄여 옮겼습니다.
  - 줄 단위 편집(hunk): difflib.SequenceMatcher 연산 코드로 buggy -> 후보를 나눕니다(공식은 ndiff 기반, 결과가 같은 경우만 다룸).
  - 1단계 정확 일치(EM): 같은 줄 범위에 같은 내용이면 신용 = 편집 줄 수, 단위 테스트 없음.
  - 2단계 wrap 일치: 예측 블록이 정답 블록 시작 줄을 덮으면 후보. 정답의 다른 버그 수정은 그대로 두고 이 블록만 바꿔 테스트를 돌려 확인.
  - 중복 검사: 예측 블록 안의 연속 부분 편집을 크기 1부터 tolerance까지 시험해 통과하는 가장 작은 크기 s를 찾고 신용 = |E| + (s-1).
    못 찾으면 신용 = |E| + min(eps*n, 여분 줄).
  - 가까운 맥락 일치(2.2)와 먼 곳 동일 편집(2.3)은 넣지 않았습니다.
정밀도 = 신용 합 / 예측 편집 줄 수(상한 1), 재현율 = 해결된 정답 블록 수 / 정답 블록 수.
테스트는 아래 작은 함수에 assert를 실행하는 것뿐입니다(신뢰할 수 있는 내 코드만 exec).
"""
import difflib, json, os, sys

# ---- 토이 과제: 점수 목록에서 (평균, 최댓값, 최솟값) ----
GT = """def stats(xs):
    total = 0
    for x in xs:
        total += x
    mean = total / len(xs)
    best = xs[0]
    for x in xs:
        if x > best:
            best = x
    worst = xs[0]
    for x in xs:
        if x < worst:
            worst = x
    return mean, best, worst
""".splitlines()


def tests_pass(src):
    ns = {}
    try:
        exec("\n".join(src), ns)
        f = ns["stats"]
        assert f([1, 2, 3]) == (2.0, 3, 1)
        assert f([5]) == (5.0, 5, 5)
        assert f([-1, -5, -3]) == (-3.0, -1, -5)
        assert f([2, 9, 4, 4]) == (4.75, 9, 2)
        return True
    except Exception:
        return False


def hunks(a, b):
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append({"i1": i1, "i2": i2, "new": b[j1:j2]})
    return out


def n_lines(h):
    return max(h["i2"] - h["i1"], len(h["new"]))


def end(h):
    return max(h["i2"] - 1, h["i1"])


def apply(lines, hs):
    res = list(lines)
    for h in sorted(hs, key=lambda h: -h["i1"]):
        res[h["i1"]:h["i2"]] = h["new"]
    return res


def line_edits(h):
    e = []
    no, nn = h["i2"] - h["i1"], len(h["new"])
    for k in range(max(no, nn)):
        if k < no and k < nn:
            e.append(("M", h["i1"] + k, h["new"][k]))
        elif k >= no:
            e.append(("A", h["i1"] + no, h["new"][k]))
        else:
            e.append(("D", h["i1"] + k, None))
    return e


def apply_edits(lines, edits):
    res = list(lines)
    adds = {}
    for t, p, s in edits:
        if t == "A":
            adds.setdefault(p, []).append(s)
    for t, p, s in sorted(edits, key=lambda e: -e[1]):
        if t == "M":
            res[p] = s
        elif t == "D":
            res[p] = None
    out = []
    for i, l in enumerate(res + [None]):
        if i in adds:
            out += adds[i]
        if l is not None and i < len(res):
            out.append(l)
    return out


def evaluate(buggy, pred, gt=GT, eps=2, test=tests_pass):
    gh, ph = hunks(buggy, gt), hunks(buggy, pred)
    n_pred = sum(n_lines(h) for h in ph)
    gt_left = list(gh)
    credit = 0
    solved = 0
    log = []
    rest = []
    for p in ph:  # 1단계 EM
        m = next((g for g in gt_left if (g["i1"], g["i2"], g["new"]) == (p["i1"], p["i2"], p["new"])), None)
        if m:
            credit += n_lines(p); solved += 1; gt_left.remove(m); log.append(("EM", n_lines(p)))
        else:
            rest.append(p)
    for p in rest:  # 2단계 wrap
        wr = [g for g in gt_left if p["i1"] <= g["i1"] <= end(p)]
        if not wr:
            log.append(("unmatched", n_lines(p))); continue
        others = [g for g in gh if g not in wr]
        ok = test(apply(apply(buggy, others), [p])) if False else test(apply(buggy, others + [p]))
        if not ok:
            log.append(("wrap_failed", n_lines(p))); continue
        gl = sum(n_lines(g) for g in wr)
        tol = max(min(eps * len(wr), n_lines(p) - gl), 0)
        if tol > 0:
            es = line_edits(p)
            found = None
            for size in range(1, tol + 1):
                for s in range(0, len(es) - size + 1):
                    if test(apply_edits(apply(buggy, others), es[s:s + size])):
                        found = size; break
                if found: break
            if found:
                tol = found - 1
        credit += gl + tol; solved += len(wr)
        for g in wr: gt_left.remove(g)
        log.append(("wrap", n_lines(p), gl, tol))
    prec = min(credit / n_pred, 1.0) if n_pred else 0.0
    rec = solved / len(gh)
    return {"precision": prec, "recall": rec, "unit": int(test(pred)), "n_pred": n_pred, "credit": credit, "log": log}


def make_bug(gt, edits):
    b = list(gt)
    for i, s in edits.items():
        b[i] = s
    return b


# 두 개의 독립 버그: 평균의 분모(줄 4), 최댓값 비교(줄 7). 줄 사이 간격 3
BUGGY = make_bug(GT, {4: "    mean = total / (len(xs) - 1)", 7: "        if x < best:"})


def cases():
    c = {}
    c["A 최소 수정(정답 그대로)"] = list(GT)
    # B1: 정답 수정 줄 바로 앞에 불필요한 가드 한 줄(같은 블록). 가드만 떼면 버그가 남아 부분 편집 검사를 못 통과하므로
    #     전체 블록(2줄)이 필수로 신용을 받는다 = eps 관용(|E|+eps 줄까지 벌점 없음)
    b = list(GT); b[4] = "    assert len(xs) > 0\n    mean = total / len(xs)"
    c["B1 정답 수정 + 같은 블록의 불필요 가드 한 줄(eps 안)"] = "\n".join(b).splitlines()
    # B2: 같은 가드를 떨어진 줄에 따로 추가: 짝지을 정답 블록이 없어 벌점
    b2 = list(GT); b2.insert(1, "    assert len(xs) > 0")
    c["B2 정답 수정 + 떨어진 곳의 불필요 가드 한 줄"] = b2
    # C: 함수 전체를 다시 씀(같은 의미, 줄 구성 다름): 한 덩어리가 두 버그를 덮음
    c["C 함수 전체 재작성(같은 의미)"] = """def stats(xs):
    n = len(xs)
    mean = sum(xs) / n
    best = max(xs)
    worst = min(xs)
    return mean, best, worst""".splitlines()
    # D: 동치 수정: 최댓값 비교(줄 7)를 고치는 대신 return에서 max()로 덮어씀(다른 위치)
    d = list(BUGGY); d[-1] = "    return mean, max(xs), worst"; d[4] = GT[4]
    c["D 동치 수정(최댓값 버그를 return에서 우회)"] = d
    # E: 버그 하나만 고침(과소 수정)
    e = list(BUGGY); e[4] = GT[4]
    c["E 과소 수정(버그 하나만)"] = e
    # F: 정답 수정 + 버그와 무관한 변수 이름 변경(worst -> lo, 4줄)
    f = list(GT)
    for i in (9, 11, 12, 13):
        f[i] = f[i].replace("worst", "lo")
    c["F 정답 수정 + 무관한 이름 변경 4줄(통과하지만 과한 편집)"] = f
    # H: 버그 바로 옆 줄들까지 이어서 이름 변경(total -> acc): 한 덩어리가 버그 줄을 덮지만 따로 떨어진 줄 1이 빠져 단독 검증 실패
    h = list(GT)
    for i in (1, 3, 4):
        h[i] = h[i].replace("total", "acc")
    c["H 정답 수정 + 이름 변경이 버그 줄과 먼 줄에 걸침"] = h
    # G: 정답 수정 + 입력 하드코딩 분기 추가
    g = list(GT); g.insert(1, "    if xs == [1, 2, 3]:\n        return 2.0, 3, 1")
    c["G 정답 수정 + 테스트 입력 하드코딩 분기"] = "\n".join(g).splitlines()
    return c


def main():
    rows = {}
    for name, cand in cases().items():
        r = evaluate(BUGGY, cand)
        rows[name] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "log"}
        rows[name]["log"] = [list(x) for x in r["log"]]
        print(f"{name:48s} P={r['precision']:.2f} R={r['recall']:.2f} unit={r['unit']} n_pred={r['n_pred']} credit={r['credit']} {r['log']}")
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_metric_results.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
