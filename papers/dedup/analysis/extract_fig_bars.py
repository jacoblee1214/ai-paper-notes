"""논문 그림 2, 3, 7의 막대 길이를 PDF 벡터에서 읽는다(논문 PDF의 막대가 벡터 사각형이라 래스터 판독이 필요 없다).

축 눈금(0, 5, 10, ... )의 쪽 좌표를 눈금 글자의 위치에서 읽어 선형 변환하고, 막대 사각형의 오른쪽 끝을 값으로 바꾼다.
막대는 같은 평가 집합 안에서 (Original, NearDup, ExactSubstr) 순서, 평가 집합은 위에서 아래로 정해진 순서다.
그림 7(a)의 검은 선은 시드 세 개의 최소~최대(막대는 중앙값)다(캡션).
실행(저장소 루트에서): .venv/bin/python dedup/analysis/extract_fig_bars.py
"""
import json
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
OUT = HERE / "fig_bars.json"

COLORS = {  # 막대 채움색 -> 훈련 데이터
    (0.8, 0.43, 0.41): "Original",
    (0.41, 0.8, 0.43): "NearDup",
    (0.43, 0.41, 0.8): "ExactSubstr",
}


def key(c):
    return tuple(round(v, 2) for v in c)


def bars(page, x_range, y_range):
    """x_range, y_range 안의 막대(높이 < 12pt, 범례 제외)를 (훈련데이터, y0, x0, x1)로 돌려준다."""
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] != "fs" or d.get("fill") is None or key(d["fill"]) not in COLORS:
            continue
        if r.height > 12 or r.width < 0.5 or not (y_range[0] <= r.y0 <= y_range[1]):
            continue
        out.append((COLORS[key(d["fill"])], r.y0, r.x0, r.x1))
    x_min = min(b[2] for b in out)
    return [b for b in out if b[2] <= x_min + 0.5]  # 범례 상자의 작은 막대 제외(축 원점에서 시작하지 않음)


def err_lines(page, x_range, y_range):
    """검은 오차 선(수평선, 색이 어두움)을 (y, x0, x1)로."""
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        c = d.get("color")
        if d["type"] == "s" and c and c[0] < 0.4 and c[1] < 0.4 and abs(r.y0 - r.y1) < 0.01 and r.width < 60:
            if y_range[0] <= r.y0 <= y_range[1] and x_range[0] <= r.x0 <= x_range[1]:
                out.append((r.y0, r.x0, r.x1))
    return out


def tick_map(page, y_tick, x_range):
    """아래쪽 축 눈금 글자(숫자)의 중심 x를 값과 짝지어 선형 변환(값 = a * x + b)을 돌려준다."""
    pts = []
    for w in page.get_text("words"):
        if abs(w[1] - y_tick) < 3 and x_range[0] < w[0] < x_range[1]:
            try:
                pts.append(((w[0] + w[2]) / 2, float(w[4])))
            except ValueError:
                pass
    (x0, v0), (x1, v1) = pts[0], pts[-1]
    a = (v1 - v0) / (x1 - x0)
    return lambda x: v0 + a * (x - x0), pts


def group(bs, sets, tv):
    """막대 목록을 y 순서로 훈련 데이터별로 나눠 평가 집합 이름에 배정한다."""
    res = {name: {} for name in sets}
    for tr in ("Original", "NearDup", "ExactSubstr"):
        rows = sorted([b for b in bs if b[0] == tr], key=lambda b: b[1])
        assert len(rows) == len(sets), (tr, len(rows))
        for name, (_, _, _, x1) in zip(sets, rows):
            res[name][tr] = round(tv(x1), 3)
    return res


def main():
    doc = fitz.open(PDF)
    out = {}
    sets5 = ["C4 Original", "C4 Duplicates", "C4 Unique", "LM1B", "Wiki40B"]

    # 그림 2 (6쪽, T5 XL): 눈금 0..35, 글자 y ~ 167
    p = doc[5]
    tv, pts = tick_map(p, 161.3, (300, 540))
    bs = [b for b in bars(p, (360, 530), (70, 160))]
    out["fig2_xl_perplexity"] = group(bs, sets5, tv)

    # 그림 3 (7쪽): 눈금 0.0..0.4 (글자 y ~ 165). 네 가지 프롬프트 출처, 위에서 아래로
    p = doc[6]
    tv, pts = tick_map(p, 163.2, (350, 530))
    bs = bars(p, (360, 520), (70, 160))
    prompts = ["train dup", "train unique", "valid in train", "valid unique"]
    out["fig3_frac_matching_continuation"] = group(bs, prompts, tv)

    # 그림 7(a) 기본 모델(110M), 시드 3개 (19쪽): 눈금 0..50
    p = doc[18]
    tv, pts = tick_map(p, 367.6, (240, 400))
    bs = bars(p, (240, 420), (270, 366))
    med = group(bs, sets5, tv)
    lines = sorted(err_lines(p, (240, 420), (270, 366)), key=lambda t: t[0])
    # 선은 훈련 데이터 순서(Original 5개, NearDup 5개, ExactSubstr 5개), 각 5개는 평가 집합 순서(위에서 아래로)
    assert len(lines) == 15, len(lines)
    # y 정렬 시 막대 순서와 같지 않으므로(막대는 평가 집합별 3개씩 묶여 있음) 평가 집합 y 순서로 나눈 뒤 훈련 데이터 순서로 배정한다
    per_set = [lines[i * 3 : (i + 1) * 3] for i in range(5)]
    rng = {name: {} for name in sets5}
    for name, ls in zip(sets5, per_set):
        for tr, (y, x0, x1) in zip(("Original", "NearDup", "ExactSubstr"), ls):
            rng[name][tr] = [round(tv(x0), 3), round(tv(x1), 3)]
    out["fig7a_base_median"] = med
    out["fig7a_base_seed_range"] = rng

    # 그림 7(b) XL (19쪽 아래): 눈금 0..35, 글자 y ~ 487
    tv, pts = tick_map(p, 487.0, (240, 420))
    bs = bars(p, (240, 420), (390, 486))
    out["fig7b_xl_perplexity"] = group(bs, sets5, tv)

    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
