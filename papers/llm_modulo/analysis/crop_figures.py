"""논문 그림 두 장(도식과 차트)을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig3.png : 그림 3 (LLM-Modulo 틀의 도식, 원문 5쪽)
  paper_fig5.png : 그림 5 (여행 계획 사례의 반복별 최종 통과율 차트, 원문 8쪽)

고른 이유: 저작자가 만든 도식과 차트다. 그림 1, 2(만화풍 개념도), 그림 4(그림 3의 변형)는 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF의 저작권 문구는 "Copyright 2024 by the author(s)"뿐이고 회사 고지는 없다.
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
    "paper_fig3.png": (4, (50, 64, 562, 340)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig5.png": (7, (60, 216, 282, 349)),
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
