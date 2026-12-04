"""논문 그림을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig2.png : 그림 2 (LaMDA-137B, 표본 수에 따른 정확도 네 과제, 원문 6쪽)
  paper_fig8.png : 그림 8 (PaLM-540B, 표본 수에 따른 정확도 열 과제, 원문 17쪽)

고른 이유: 저작자가 만든 차트다(사진, 사람 얼굴, 데이터셋 예시 없음).
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 회사 저작권 고지는 없다(pdftotext로 copyright, ©, license 검색).
잘라낸 영역은 쪽 좌표(pt)이며 캡션 글자는 포함하지 않는다.
실행: python3 -I analysis/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig2.png": (5, (100, 232, 500, 306)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig8.png": (16, (104, 80, 508, 322)),
}


def trim(img):
    bg = Image.new("RGB", img.size, (255, 255, 255))
    box = ImageChops.difference(img.convert("RGB"), bg).getbbox()
    return img.crop(box) if box else img


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    for name, (pi, (x0, y0, x1, y1)) in JOBS.items():
        pix = doc[pi].get_pixmap(dpi=200, clip=pymupdf.Rect(x0, y0, x1, y1))
        tmp = OUT / (name + ".tmp.png")
        pix.save(tmp)
        img = trim(Image.open(tmp))
        img.save(OUT / name)
        tmp.unlink()
        print("wrote", OUT / name, img.size)
