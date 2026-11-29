"""논문 그림 네 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig2.png : 그림 2 (반복 가지치기·증류 개요 도식, 원문 3쪽)
  paper_fig3.png : 그림 3 (구조 탐색 도식, 원문 5쪽)
  paper_fig4.png : 그림 4 (증류 손실 도식, 원문 5쪽)
  paper_fig6.png : 그림 6 (폭 대 깊이+폭 재학습 손실 곡선, 원문 18쪽)

고른 이유: 저작자가 만든 도식과 그래프다. 사진, 얼굴, 데이터셋 예시, 생성 이미지는 이 논문에 없다.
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
    "paper_fig2.png": (2, (130, 568, 470, 676)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (4, (112, 70, 520, 172)),
    "paper_fig4.png": (4, (118, 232, 498, 356)),
    "paper_fig6.png": (17, (150, 70, 458, 208)),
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
