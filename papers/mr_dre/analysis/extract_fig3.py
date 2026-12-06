"""Mr Dre arXiv v2 그림 3(내용 피드백 4회차, 에이전트 5개)의 인쇄된 백분율 라벨을 PDF 텍스트 좌표에서 읽는다.
눈으로 읽지 않고 pymupdf 단어 좌표를 쓴다. 라벨은 마커 근처에 찍히므로 x로 회차, y로 계열(위쪽 = 값이 큼)을 구분한다.
실행: 저장소 루트에서  python3 -I mr_dre/analysis/extract_fig3.py
"""
import json, os, re
import fitz  # pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(os.path.dirname(HERE), "paper", "paper.pdf")
AG = ["OpenAI DR", "Sonar DR", "LC ODR", "Tongyi DR", "DR Tulu"]
p = fitz.open(PDF)[7]
W = p.get_text("words")
pct = [(w[0], w[1], w[2], w[3], float(w[4][:-1])) for w in W if re.fullmatch(r"\d+%", w[4])]
# 회차 눈금(중간·아래 행): y 227(증분 행)과 y 280(파손 행)의 숫자 2,3,4
def tick_x(y0):
    t = [(round((w[0] + w[2]) / 2, 1)) for w in W if w[4] in ("2", "3", "4") and abs(w[1] - y0) < 3]
    return t
tx_inc, tx_brk = tick_x(227), tick_x(280)
tx_cov = [round((w[0] + w[2]) / 2, 1) for w in W if w[4] in ("1", "2", "3", "4") and 150 < w[1] < 160]
rows = {"cov": (60, 160, tx_cov, [1, 2, 3, 4]), "inc": (160, 228, tx_inc, [2, 3, 4]), "brk": (232, 288, tx_brk, [2, 3, 4])}
out = {}
for row, (y0, y1, tx, turns) in rows.items():
    for a in range(5):
        cols = tx[a * len(turns):(a + 1) * len(turns)]
        left = cols[0] - (13 if row == "cov" else 14)  # 눈금 라벨(축 값)은 이보다 왼쪽
        res = {t: [] for t in turns}
        for (x0, yy0, x1, yy1, v) in pct:
            xc = (x0 + x1) / 2
            if not (y0 <= yy0 < y1) or xc < left or xc > cols[-1] + 12:
                continue
            j = min(range(len(cols)), key=lambda k: abs(cols[k] - xc))
            if abs(cols[j] - xc) > 9:
                continue
            res[turns[j]].append((round(yy0, 1), v))
        out.setdefault(AG[a], {})[row] = {t: [v for _, v in sorted(res[t])] for t in turns}  # y 오름차순 = 값 내림차순
json.dump(out, open(os.path.join(HERE, "fig3_results.json"), "w"), ensure_ascii=False, indent=1)
for a, r in out.items():
    print(a)
    for row, d in r.items():
        print("  ", row, d)
