"""논문 PDF의 벡터 그림에서 선·점·막대 좌표를 뽑아 .scratch/vec_page<N>.json 으로 저장한다.
사용: python3 analysis/extract_vectors.py paper/paper.pdf <쪽번호(1부터)> ...
출력은 PDF 점 좌표(pt)와, 같은 쪽의 눈금 글자 위치다. 데이터 값으로 바꾸는 보정은 recompute_figures.py가 한다."""
import sys, json, pymupdf

def col(c):
    return None if c is None else tuple(round(x, 3) for x in c)

def dump(pdf, pno):
    page = pymupdf.open(pdf)[pno - 1]
    out = {"page": pno, "grid_h": [], "grid_v": [], "lines": [], "markers": [], "bars": [], "words": []}
    for dr in page.get_drawings():
        items, w = dr["items"], dr.get("width")
        kinds = [i[0] for i in items]
        c, f = col(dr.get("color")), col(dr.get("fill"))
        r = dr["rect"]
        if kinds == ["l"] and w and w < 0.5 and c == (0.8, 0.8, 0.8):
            (out["grid_h"] if abs(r.y1 - r.y0) < 0.01 else out["grid_v"]).append(round(r.y0 if abs(r.y1 - r.y0) < 0.01 else r.x0, 2))
        elif all(k == "l" for k in kinds) and w and w > 1.5 and f is None:
            pts = [(round(items[0][1].x, 2), round(items[0][1].y, 2))] + [(round(i[2].x, 2), round(i[2].y, 2)) for i in items]
            out["lines"].append({"color": c, "width": round(w, 2), "pts": pts})
        elif kinds and kinds[0] == "c" and f is not None and 3 < (r.x1 - r.x0) < 6 and abs((r.x1 - r.x0) - (r.y1 - r.y0)) < 0.3:
            out["markers"].append({"color": f, "cx": round((r.x0 + r.x1) / 2, 2), "cy": round((r.y0 + r.y1) / 2, 2)})
        elif kinds == ["re"] and f is not None and f != (1.0, 1.0, 1.0):
            out["bars"].append({"color": f, "x0": round(r.x0, 2), "x1": round(r.x1, 2), "y0": round(r.y0, 2), "y1": round(r.y1, 2)})
    out["words"] = [{"t": w[4], "x0": round(w[0], 1), "y0": round(w[1], 1), "x1": round(w[2], 1), "y1": round(w[3], 1)} for w in page.get_text("words")]
    return out

if __name__ == "__main__":
    pdf = sys.argv[1]
    for p in sys.argv[2:]:
        d = dump(pdf, int(p))
        json.dump(d, open(f".scratch/vec_page{p}.json", "w"), ensure_ascii=False)
        print(p, "lines", len(d["lines"]), "markers", len(d["markers"]), "bars", len(d["bars"]), "gridH", len(d["grid_h"]), "gridV", len(d["grid_v"]))
