"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/에 저장한다(분석 판 arXiv v2).

  paper_fig1.png : 그림 1 (PB-Adv 점수 막대 차트, 원문 2쪽)
  paper_fig2.png : 그림 2 (비용 대 성능 차트, 원문 3쪽)
  paper_fig4.png : 그림 4 (파이프라인 도식, 원문 12쪽)

고른 이유: 저작자가 만든 차트와 도식이고 문제 원문, 풀이 원문, 프롬프트 전문, 사진, 로고가 없다.
그림 3, 6은 문항 번호가 든 점수 곡선이라 넣지 않고, 그림 5는 막대 차트지만 우리 차트로 대신한다. 그림 7은 혼동행렬이라 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0이고 원문 PDF에 © 또는 All rights reserved 표시가 없다(pdftotext 확인).
잘라낸 영역은 쪽 좌표(pt)이며 캡션 글자는 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (1, (140, 130, 480, 272)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig2.png": (2, (150, 445, 470, 608)),
    "paper_fig4.png": (11, (160, 120, 465, 315)),
}


def trim(img: Image.Image) -> Image.Image:
    bg = Image.new("RGB", img.size, (255, 255, 255))
    box = ImageChops.difference(img.convert("RGB"), bg).getbbox()
    return img.crop(box) if box else img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    for name, (page_idx, (x0, y0, x1, y1)) in JOBS.items():
        pix = doc[page_idx].get_pixmap(dpi=300, clip=pymupdf.Rect(x0, y0, x1, y1))
        tmp = OUT / (name + ".tmp.png")
        pix.save(tmp)
        img = trim(Image.open(tmp))
        img.save(OUT / name)
        tmp.unlink()
        print("wrote", OUT / name, img.size)


if __name__ == "__main__":
    main()
