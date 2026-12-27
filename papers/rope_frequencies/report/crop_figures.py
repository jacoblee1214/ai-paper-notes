"""논문 그림 세 장을 원문 PDF(arXiv v3)에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (RoPE로 위치형 attention head를 만드는 구성 도식, 원문 2쪽)
  paper_fig2.png : 그림 2 (상수 q,k와 가우스 q,k의 활성 대 거리 차트, 원문 4쪽)
  paper_fig3.png : 그림 3 (층별·주파수별 q, k 노름 히트맵 차트, 원문 6쪽)

고른 이유: 저자가 만든 도식과 차트다. 사진, 데이터셋 예시, 사람 얼굴, 모델 출력 원문, 로고가 없다.
라이선스: arXiv abs 페이지는 CC BY 4.0이고 원문 PDF에 저작권(©, All rights reserved) 고지가 없다(pdftotext 확인).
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
    "paper_fig1.png": (1, (80, 64, 560, 228)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig2.png": (3, (96, 64, 560, 232)),
    "paper_fig3.png": (5, (100, 64, 560, 224)),
}


def trim(img: Image.Image) -> Image.Image:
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
