"""논문 그림 세 장(차트만)을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig3.png : 그림 3 (모델 계열별 FID 대 추론 시간 산점도. 원문 2쪽. 생성 이미지·사진 없음)
  paper_fig5.png : 그림 5 (파라미터 수 N에 대한 스케일링 법칙 네 패널. 원문 8쪽)
  paper_fig6.png : 그림 6 (계산량 C_min에 대한 스케일링 법칙 네 패널. 원문 9쪽)

그림 1, 2, 4, 7, 8, 10, 11은 생성 이미지·사진이 있어 쓰지 않는다. 라이선스: arXiv abs 페이지가 CC0 1.0이다.
실행: python3 -I report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig3.png": (1, (306, 538, 502, 690)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig5.png": (7, (106, 168, 506, 296)),
    "paper_fig6.png": (8, (104, 68, 506, 283)),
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
