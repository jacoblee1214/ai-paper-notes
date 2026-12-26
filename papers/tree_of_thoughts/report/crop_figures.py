"""논문 그림 세 장을 원문 PDF에서 잘라 report/figures/paper_fig*.png 로 저장한다.

  paper_fig1.png : 그림 1 (문제 풀이 접근의 도식, 원문 2쪽)
  paper_fig3.png : 그림 3 (Game of 24의 방문 노드 대 성공률(a)과 단계별 실패(b), 원문 6쪽)
  paper_fig5.png : 그림 5 (Creative Writing의 GPT-4 점수 상자그림(a)과 사람 비교(b), 원문 7쪽)

라이선스: arXiv abs 페이지가 CC BY 4.0이고 PDF에 회사 저작권 고지가 없다. 세 장 모두 도식·차트이고 프롬프트·모델 출력 문장이 없어 공개본에 넣는다.
(그림 2, 4, 6은 생각·프롬프트·모델 출력 예시를 담고 있어 쓰지 않는다.)
실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (1, (100, 70, 580, 233)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (5, (236, 72, 560, 196)),
    "paper_fig5.png": (6, (105, 255, 368, 373)),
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
