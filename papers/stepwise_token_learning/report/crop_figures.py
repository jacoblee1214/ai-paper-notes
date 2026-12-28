"""논문 그림을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (토큰 손실 궤적과 학습 시간 스펙트럼 개요, 원문 2쪽)
  paper_fig3.png : 그림 3 (스텝 축 분해, 원문 6쪽)
  paper_fig4.png : 그림 4 (데이터 축, 원문 7쪽)
  paper_fig5.png : 그림 5 (모델 축, 원문 8쪽)
  paper_fig6.png : 그림 6 (학습 분포 재조정, 원문 9쪽)

고른 이유: 저작자가 만든 그래프(도식과 차트)다. 사진, 얼굴, 생성 이미지는 이 논문에 없다.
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
    "paper_fig1.png": (1, (100, 50, 512, 240)),
    "paper_fig3.png": (5, (104, 66, 510, 281)),
    "paper_fig4.png": (6, (104, 66, 510, 218)),
    "paper_fig5.png": (7, (104, 66, 510, 214)),
    "paper_fig6.png": (8, (104, 64, 510, 224)),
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
