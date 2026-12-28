"""논문 그림 네 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (670M 풀과 필터 5종, 모델 크기별 손실 곡선, 원문 4쪽)
  paper_fig3.png : 그림 3 (무작위 문자열·섞은 단어 주입, 원문 6쪽)
  paper_fig5.png : 그림 5 (교차점 대 풀 크기, 원문 7쪽)
  paper_fig6.png : 그림 6 (계산 목표 대 풀 크기, 원문 7쪽)

고른 이유: 저작자가 만든 그래프다. 그림 4(주입 문서 예시 글자)는 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 © 또는 All rights reserved 표시가 없다(pdftotext 확인).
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
    "paper_fig1.png": (3, (96, 56, 508, 196)),
    "paper_fig3.png": (5, (96, 56, 508, 281)),
    "paper_fig5.png": (6, (96, 54, 508, 316)),
    "paper_fig6.png": (6, (338, 506, 506, 622)),
}


def trim(img):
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
