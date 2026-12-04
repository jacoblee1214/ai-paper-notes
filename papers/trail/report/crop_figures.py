"""논문 그림 두 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (오류 분류 체계 도식, 원문 1쪽)
  paper_fig3a.png, paper_fig3b.png : 그림 3(a) 오류 범주별 개수 막대, 3(b) trace당 오류 수 히스토그램 (원문 6쪽; 쪽 크기 A4, 좌표는 PyMuPDF get_image_info의 이미지 bbox)

고른 이유: 분류 체계 도식(그림 1)과 통계 차트(그림 3)다. 그림 2(trace 예시 텍스트), 4(히트맵), 5는 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 © 또는 All rights reserved 표시가 없다(pdftotext 확인).
잘라낸 영역은 쪽 좌표(pt)이며 캡션 글자는 포함하지 않는다.

실행: python3 -I report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (0, (307, 213, 523, 385)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3a.png": (5, (71, 73, 329, 228)),
    "paper_fig3b.png": (5, (334, 71, 524, 185)),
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
