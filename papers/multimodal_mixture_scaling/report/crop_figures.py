"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (남겨 둔 3런의 예측 곡선과 관측값, 원문 2쪽)
  paper_fig2.png : 그림 2 (텍스트+비전, 텍스트+오디오 반복 실험의 모델 크기별 손실, 원문 3쪽)
  paper_fig3.png : 그림 3 (모달리티 간 전이 행렬과 반복 에폭의 가치, 원문 8쪽)

고른 이유: 저작자가 만든 그래프와 행렬이다. 사진, 데이터셋 예시, 사람 얼굴이 든 그림은 이 논문에 없다.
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
    "paper_fig1.png": (1, (60, 50, 552, 188)),
    "paper_fig2.png": (2, (60, 50, 552, 200)),
    "paper_fig3.png": (7, (60, 50, 552, 190)),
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
