"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig3.png : 그림 3 (선형 회귀 모의: 한 단계 이론·경험 지형과 60라운드 궤적, 원문 9쪽)
  paper_fig4.png : 그림 4 (MNIST CVAE의 라운드별 FID: 합성 표본 수와 검증기 품질, 원문 10쪽)
  paper_fig5.png : 그림 5 (XSUM ROUGE-1: 필터 대 비필터, 원문 10쪽)

고른 이유: 저작자가 만든 그래프다. 그림 1(MNIST 숫자 이미지)은 데이터셋 예시라 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 © 또는 All rights reserved 표시가 없다(pdftotext 확인).
잘라낸 영역은 쪽 좌표(pt)이며 캡션은 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig3.png": (8, (80, 62, 530, 324.5)),
    "paper_fig4.png": (9, (80, 62, 530, 189.6)),
    "paper_fig5.png": (9, (326, 436, 530, 566)),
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
