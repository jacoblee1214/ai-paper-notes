"""논문 그림 다섯 장(차트만)을 원문 PDF에서 잘라 report/figures/paper_fig*.png 로 저장한다.

  paper_fig2.png : 그림 2 (수학 4개 벤치마크 x 4개 모델의 pass@k, 원문 4쪽)
  paper_fig3.png : 그림 3 (LiveCodeBench, DeepCoder-14B, 원문 7쪽)
  paper_fig4.png : 그림 4 (HumanEval+, MBPP+, MathVista, MathVision, 원문 7쪽)
  paper_fig8.png : 그림 8 (RL 알고리즘과 학습 단계, 원문 10쪽)
  paper_fig9.png : 그림 9 (Magistral-Medium, 원문 11쪽)

라이선스: arXiv abs 페이지가 CC BY 4.0 이라 차트 게시 가능(README 참고). 생성 이미지·예시 문장이 든 그림 1, 20, 21은 쓰지 않는다.
실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig2.png": (3, (40, 66, 575, 476)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (6, (395, 258, 560, 392)),
    "paper_fig4.png": (6, (60, 62, 560, 180)),
    "paper_fig8.png": (9, (40, 66, 575, 321)),
    "paper_fig9.png": (10, (272, 190, 560, 334)),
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
