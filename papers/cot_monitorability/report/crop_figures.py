"""논문 그림 1(Transformer 정보 흐름 도식)을 원문 PDF에서 잘라 report/figures/paper_fig1.png로 저장한다.

고른 이유: 저자가 그린 도식이고 사진, 사람 얼굴, 제3자 로고, 데이터셋 예시가 없다. 논문의 그림은 이것 하나뿐이다.
라이선스: arXiv abs 페이지는 CC BY 4.0, 원문 PDF(v2)에 저작권 고지(©, All rights reserved)가 없다(pdftotext 확인).
잘라낸 영역은 쪽 좌표(pt)이며 캡션은 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {"paper_fig1.png": (2, (100, 70, 520, 322))}  # 0-based 쪽 번호, 자를 영역(pt)


def trim(img):
    bg = Image.new("RGB", img.size, (255, 255, 255))
    box = ImageChops.difference(img.convert("RGB"), bg).getbbox()
    return img.crop(box) if box else img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    for name, (page_idx, (x0, y0, x1, y1)) in JOBS.items():
        pix = doc[page_idx].get_pixmap(dpi=200, clip=pymupdf.Rect(x0, y0, x1, y1))
        tmp = OUT / (name + ".tmp.png")
        pix.save(tmp)
        img = trim(Image.open(tmp))
        img.save(OUT / name)
        tmp.unlink()
        print("wrote", OUT / name, img.size)


if __name__ == "__main__":
    main()
