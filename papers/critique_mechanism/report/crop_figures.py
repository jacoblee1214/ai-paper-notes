"""논문 그림 두 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig5.png : 그림 5 (조향 계수별 테스트타임 스케일링 정확도 차트, 원문 8쪽)
  paper_fig2.png : 그림 2 (모델별 생각-답 정오 4분면 파이 차트, 원문 4쪽)

고른 이유: 저작자가 만든 차트다(사진·사람 얼굴 없음). 그림 1은 GSM8K 문항 예시가 들어 있어 뺐다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 회사 저작권 고지는 없다(pdftotext로 copyright, license 검색).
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
    "paper_fig2.png": (3, (316, 289, 506, 405)),   # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig5.png": (7, (297, 333, 506, 564)),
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
