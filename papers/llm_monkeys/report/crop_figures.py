"""논문 그림 세 장(차트만)을 원문 PDF에서 잘라 report/figures/paper_fig*.png 로 저장한다.

  paper_fig2.png : 그림 2 (다섯 과제의 coverage 곡선, 원문 5쪽)
  paper_fig5.png : 그림 5 (거듭제곱 적합, 원문 8쪽)
  paper_fig7.png : 그림 7 (coverage 대 다수결·보상 모델 선택, 원문 10쪽)

라이선스: arXiv abs 페이지가 CC BY 4.0 이라 차트 게시 가능(README 참고). 사진·예시 문장이 든 그림 1, 8은 쓰지 않는다.
실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig2.png": (4, (40, 60, 575, 268)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig5.png": (7, (40, 60, 575, 330)),
    "paper_fig7.png": (9, (40, 60, 575, 237)),
}


def trim(img: Image.Image) -> Image.Image:
    bg = Image.new("RGB", img.size, (255, 255, 255))
    box = ImageChops.difference(img.convert("RGB"), bg).getbbox()
    return img.crop(box) if box else img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    for name, (page_idx, (x0, y0, x1, y1)) in JOBS.items():
        pix = doc[page_idx].get_pixmap(dpi=220, clip=pymupdf.Rect(x0, y0, x1, y1))
        tmp = OUT / (name + ".tmp.png")
        pix.save(tmp)
        img = trim(Image.open(tmp))
        img.save(OUT / name)
        tmp.unlink()
        print("wrote", OUT / name, img.size)


if __name__ == "__main__":
    main()
