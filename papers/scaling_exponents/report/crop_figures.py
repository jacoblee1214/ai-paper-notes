"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/에 저장한다 (도식·차트만).

  paper_fig3.png : 그림 3 (Adam, 개입 순서별 26.8B까지 eval loss, 원문 10쪽)
  paper_fig4.png : 그림 4 (학습률 스윕과 최적 학습률 멱법칙 적합, 원문 11쪽)
  paper_fig7.png : 그림 7 (epsilon 완화 세 가지와 동치류 비교, 원문 17쪽)

라이선스: arXiv abs 페이지는 CC BY 4.0, 원문 PDF의 저작권 표기는 "Copyright 2024 by the author(s)"뿐이다.
잘라낸 영역은 쪽 좌표(pt)이며 캡션 글자는 포함하지 않는다. 그림 2(정렬 비율 곡선)는 넣지 않았다(차트지만 일곱 패널 이상으로 작아 읽기 어렵다).
실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig3.png": (9, (48, 61, 566, 180)),
    "paper_fig4.png": (10, (48, 61, 566, 277)),
    "paper_fig7.png": (16, (48, 61, 566, 182)),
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
