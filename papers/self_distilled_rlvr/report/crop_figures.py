"""논문 그림을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig1.png : 그림 1 (Qwen3-VL-8B 학습 곡선과 막대 비교, 원문 1쪽)
  paper_fig3.png : 그림 3 (누출 횟수, 검증 점수, KL 발산, 원문 4쪽)
  paper_fig5.png : 그림 5 (학습 보상, 엔트로피, 클립 비율, 원문 12쪽)

고른 이유: 저작자가 만든 그래프(차트)다. 그림 2(모델 출력 원문), 그림 4(체크·엑스 아이콘이 든 개요 도식),
그림 6(문제 이미지와 풀이 원문이 든 토큰 히트맵)은 공개본에 넣지 않는다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 © 또는 All rights reserved 표시가 없다(pdftotext 확인).
원문 1쪽 머리의 회사 로고(JD)는 잘라낸 영역에 들어 있지 않다. 캡션 글자는 포함하지 않는다.

실행: python3 report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig1.png": (0, (86, 530, 530, 660)),     # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (3, (56, 220, 556, 358)),
    "paper_fig5.png": (11, (60, 96, 556, 233)),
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
