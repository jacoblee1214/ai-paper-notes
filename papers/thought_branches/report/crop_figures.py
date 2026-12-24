"""논문 그림 네 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig2.png : 그림 2 (문장 범주별 resilience, 원문 3쪽)
  paper_fig3.png : 그림 3 (문장 범주별 counterfactual++ 중요도, 원문 4쪽)
  paper_fig4.png : 그림 4 (문장 삽입 방식별 결과 변화, 원문 5쪽)
  paper_fig5.png : 그림 5 (힌트 CoT 이식 후 힌트 답 비율, 원문 7쪽)

고른 이유: 저작자가 만든 차트다. 그림 1(만화 아이콘과 CoT 문장), 그림 6(이력서 CoT 문장 예시)과
부록 그림은 공개본에 넣지 않는다.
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
    "paper_fig2.png": (2, (125, 480, 475, 624)),   # 0-based 쪽 번호, 자를 영역(pt, 이미지 개체 위치 기준)
    "paper_fig3.png": (3, (125, 158, 475, 299)),
    "paper_fig4.png": (4, (108, 62, 506, 252)),
    "paper_fig5.png": (6, (142, 92, 470, 232)),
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
