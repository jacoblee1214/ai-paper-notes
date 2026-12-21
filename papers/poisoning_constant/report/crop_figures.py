"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig2.png  : 그림 2 (DoS 공격 성공 대 모델·데이터 크기, 원문 3쪽)
  paper_fig14.png : 그림 14 (설정별 트리거·대조 perplexity, 원문 21쪽)
  paper_fig7.png  : 그림 7 (GPT-3.5 미세조정 ASR, 원문 8쪽)

고른 이유: 저작자가 만든 차트다. 그림 1(원문 2쪽)은 오염 문서와 유해 출력의 예시 그림이라 넣지 않는다.
오염 문서 예시, 트리거 문자열, 유해 출력이 든 부분은 자르지 않는다. 잘라낸 그림에는 그런 글이 없다(눈으로 확인).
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
    "paper_fig2.png": (2, (100, 74, 512, 226)),     # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig14.png": (20, (100, 152, 512, 566)),
    "paper_fig7.png": (7, (108, 62, 510, 222)),
}


def trim(img: Image.Image) -> Image.Image:
    bg = Image.new("RGB", img.size, (255, 255, 255))
    box = ImageChops.difference(img.convert("RGB"), bg).getbbox()
    return img.crop(box) if box else img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    for name, (page_idx, (x0, y0, x1, y1)) in JOBS.items():
        pix = doc[page_idx].get_pixmap(dpi=250, clip=pymupdf.Rect(x0, y0, x1, y1))
        tmp = OUT / (name + ".tmp.png")
        pix.save(tmp)
        img = trim(Image.open(tmp))
        img.save(OUT / name)
        tmp.unlink()
        print("wrote", OUT / name, img.size)


if __name__ == "__main__":
    main()
