"""논문 그림을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (iso-depth FLOPs·고유 파라미터 비율과 계산 최적 손실, 원문 2쪽)
  paper_fig3.png : 그림 3 (예산별 손실 대 고유 파라미터 N, 원문 5쪽)
  paper_fig5.png : 그림 5 (truncated BPTT와 hyperconnections의 같은 곡선, 원문 8쪽)

고른 이유: 저작자가 만든 그래프(차트)다. 그림 2(아키텍처 도식)에는 예시 문장("What is 12x5?")이 들어 있어 공개본에 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 회사·출판사 저작권 고지가 없다(NeurIPS 2026 머리글만 있음, pdftotext 확인).
캡션 글자는 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (1, (60, 80, 560, 220)),     # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (4, (60, 60, 560, 300)),
    "paper_fig5.png": (7, (60, 183, 560, 352)),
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
