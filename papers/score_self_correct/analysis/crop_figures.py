"""논문 그림 두 장(차트)을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (MATH 자기 수정 막대와 추론 계산량 곡선, 원문 2쪽)
  paper_fig5.png : 그림 5 (고정 대 자기 생성 첫 시도의 수정률, 원문 7쪽)
  paper_fig6.png : 그림 6 (표준 다회차 RL의 붕괴, 원문 8쪽)

고른 이유: 저작자가 만든 차트다. 그림 2(수학 풀이 예시 텍스트), 그림 3, 7(방법 도식)과 그림 4(편집 거리 히스토그램, 넣을 수는 있으나 생략)는 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 © 또는 copyright 표시가 없다(pdftotext 확인).
잘라낸 영역은 쪽 좌표(pt)이며 캡션 글자는 포함하지 않는다.

실행: cd analysis && python3 crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (1, (60, 84, 560, 252)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig5.png": (6, (268, 380, 556, 528)),
    "paper_fig6.png": (7, (60, 84, 556, 242)),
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
