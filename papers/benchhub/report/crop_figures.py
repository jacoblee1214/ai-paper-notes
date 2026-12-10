"""논문 그림 세 장(차트)을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig5.png : 그림 5 (범주별 모델 순위 선 그래프, 영어, 원문 7쪽)
  paper_fig6.png : 그림 6 (비슷한 전체 정확도 모델 쌍의 프로필 격차, 원문 7쪽)
  paper_fig7.png : 그림 7 (표집 전략 4개에서의 모델 순위, 원문 8쪽)

고른 이유: 저작자가 만든 차트이고 사진, 데이터셋 예시, 얼굴, 생성물이 없다. 그림 1은 예시 문항이 든 개념도,
그림 8은 웹 화면 캡처라 넣지 않는다. 라이선스: arXiv abs 페이지는 CC BY 4.0이고 PDF에 ©나 All rights reserved 표시가 없다(pdftotext 확인).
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
    "paper_fig5.png": (6, (100, 60, 512, 222)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig6.png": (6, (100, 252, 512, 458)),
    "paper_fig7.png": (7, (100, 60, 512, 210)),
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
        print(name, img.size)


if __name__ == "__main__":
    main()
