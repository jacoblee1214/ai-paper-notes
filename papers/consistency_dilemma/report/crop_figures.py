"""논문 그림 두 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (생성자-평가자 검사의 공통 구조와 불일치 예시 도식, 원문 3쪽)
  paper_fig4.png : 그림 4 (모델별 자기 일관성 대 오류 취약성 산점도, 원문 8쪽)

고른 이유: 저작자가 만든 도식과 차트다(사진·데이터셋 예시·사람 얼굴 없음).
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF의 "Copyright 2026 by the author(s)"는 저자 표기이고 회사 저작권 고지는 없다.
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
    "paper_fig1.png": (2, (54, 60, 545, 290)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig4.png": (7, (54, 58, 545, 232)),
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
