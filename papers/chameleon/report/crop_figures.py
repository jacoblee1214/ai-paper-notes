"""논문 그림 네 장을 원문 PDF(arXiv v2)에서 잘라 report/figures/에 저장한다.

  paper_fig5.png  : 그림 5 (출력 노름과 QK-norm·드롭아웃 절제 곡선 세 패널, 원문 6쪽)
  paper_fig6.png  : 그림 6 (7B·34B 학습 곡선, 이미지 생성 없는 7B, 34B 노름 재배치 세 패널, 원문 7쪽)
  paper_fig9.png  : 그림 9 (과제 충족률 막대와 쌍별 승·무·패 막대, 원문 12쪽)
  paper_fig10.png : 그림 10 (질문별 평가자 일치 막대, 원문 13쪽)

고른 이유: 저작자가 그린 차트이고 사진·생성 이미지·예시 문장·로고가 없다. 그림 1–4, 7, 8은 사진·모델 출력·프롬프트 예시가 있어 자르지 않았다.
라이선스: arXiv abs 페이지는 CC BY 4.0이고 원문 PDF에 ©·copyright 표시가 없다(pdftotext 확인). 캡션 글자는 포함하지 않는다.
실행: python3 -I report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig5.png": (5, (60, 58, 560, 176)),
    "paper_fig6.png": (6, (60, 58, 560, 176)),
    "paper_fig9.png": (11, (60, 60, 560, 266)),
    "paper_fig10.png": (12, (110, 372, 500, 612)),
}


def trim(img):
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
