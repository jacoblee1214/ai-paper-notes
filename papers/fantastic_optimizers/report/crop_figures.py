"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (AdamW 학습률 조정, 옵티마이저별 최적 weight decay, 크기별 속도 향상, 행렬 대 스칼라; 원문 2쪽)
  paper_fig3.png : 그림 3 (옵티마이저별 속도 향상 추정; 원문 10쪽)
  paper_fig5.png : 그림 5 (조정이 필요한 이유; 원문 12쪽)

고른 이유: 저작자가 그린 그래프다(사진, 데이터셋 예시, 얼굴 없음). 라이선스: arXiv abs 페이지는 CC BY 4.0.
원문 PDF에 © 또는 All rights reserved 표시가 없다(pdftotext 확인). 캡션 글자는 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (1, (60, 62, 560, 392)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (9, (40, 350, 575, 470)),
    "paper_fig5.png": (11, (60, 66, 560, 392)),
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
