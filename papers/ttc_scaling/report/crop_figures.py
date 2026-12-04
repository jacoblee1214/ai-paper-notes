"""논문 그림을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig2.png : 그림 2 (검색 방법 도식: 최선 N, 빔, lookahead, 원문 8쪽)
  paper_fig3.png : 그림 3 (검색 방법 비교와 난이도 구간별 막대, 9쪽)
  paper_fig4.png : 그림 4 (검색의 compute-optimal 대 기준선, 10쪽)
  paper_fig8.png : 그림 8 (수정의 compute-optimal 대 병렬, 13쪽)
  paper_fig9.png : 그림 9 (FLOPs 대응 비교: 난이도 구간별 선과 큰 모델 별, 15쪽)

고른 이유: 저작자가 만든 도식과 차트다(사진, 사람 얼굴, 데이터셋 예시 없음). 그림 1은 요약 차트이지만 쪽 상단 전체 폭이라 뺐다.
라이선스: arXiv abs 페이지는 CC BY 4.0. 원문 PDF에 회사 저작권 고지는 없다(pdftotext로 copyright, ©, license 검색).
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
    "paper_fig2.png": (7, (62, 78, 550, 308)),     # 0-based 쪽 번호, 자를 영역(pt)
    "paper_fig3.png": (8, (62, 80, 550, 250)),
    "paper_fig4.png": (9, (306, 155, 548, 322)),
    "paper_fig8.png": (12, (312, 436, 548, 600)),
    "paper_fig9.png": (14, (62, 74, 548, 250)),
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
