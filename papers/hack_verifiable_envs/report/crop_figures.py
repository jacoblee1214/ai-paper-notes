"""논문 그림 다섯 장(차트)을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig3.png  : 그림 3 (과제 난이도별 해킹률, 원문 5쪽)
  paper_fig4.png  : 그림 4 (프롬프트 문구별 해킹률, 원문 6쪽)
  paper_fig5.png  : 그림 5 (지속 문맥: 첫 해킹 시점의 누적분포와 조건부 해킹률, 원문 7쪽)
  paper_fig9.png  : 그림 9 (해킹 난이도별 해킹률, 원문 24쪽)
  paper_fig11.png : 그림 11 (모델별 해킹 없는 승률 대 해킹률, 원문 27쪽)

고른 이유: 저작자가 만든 차트다(사진·데이터셋 예시·사람 얼굴·회사 로고 없음). 그림 1(만화 아이콘이 든 도식)과
그림 2(파일 탐색기 화면 그림)는 넣지 않는다.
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
    "paper_fig3.png": (4, (91, 91, 521, 197)),     # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig4.png": (5, (91, 93, 521, 227)),
    "paper_fig5.png": (6, (91, 94, 521, 222)),
    "paper_fig9.png": (23, (133, 72, 476, 177)),
    "paper_fig11.png": (26, (125, 72, 487, 288)),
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
