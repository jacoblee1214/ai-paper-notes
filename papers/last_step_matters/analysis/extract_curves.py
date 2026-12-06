"""PDF 벡터 좌표에서 그림의 곡선 점을 읽는다 (눈 읽기 대신).
사용: python3 -I extract_curves.py <pdf> <쪽(1부터)> <y0_pdf좌표> <y1_pdf좌표> <y0값> <y1값>
선 시리즈(구간 10개 이상의 폴리라인)를 색별로 출력한다.
"""
import sys, json, pymupdf

def series(page, min_pts=11):
    out = []
    for d in page.get_drawings():
        if d['type'] != 's' or d.get('fill') is not None:
            continue
        items = d['items']
        if len(items) < min_pts - 1 or any(it[0] != 'l' for it in items):
            continue
        pts = [items[0][1]] + [it[2] for it in items]
        out.append((tuple(round(c, 3) for c in d['color']), [(p.x, p.y) for p in pts]))
    return out

def to_val(y, y0, y1, v0, v1):
    return v0 + (y - y0) * (v1 - v0) / (y1 - y0)

if __name__ == '__main__':
    pdf, pg, y0, y1, v0, v1 = sys.argv[1], int(sys.argv[2]), *map(float, sys.argv[3:7])
    page = pymupdf.open(pdf)[pg - 1]
    res = [{'color': c, 'values': [round(to_val(y, y0, y1, v0, v1), 3) for _, y in pts]} for c, pts in series(page)]
    print(json.dumps(res))
