"""논문 그림 두 장을 원문 PDF에서 잘라 report/figures/에 저장한다.

  paper_fig4.png : 그림 4 (Reddit에서 안내 단계를 빼는 비율별 성공률 막대, 원문 8쪽)
  paper_fig5.png : 그림 5 (GPT-4.1-mini ReAct 오류 유형 원 그래프 6개, 원문 8쪽)

고른 이유: 저작자가 그린 차트만 넣는다. 그림 1, 2, 6은 제3자 게임 아트(CUTERPG 팩)가 든 환경 렌더라 넣지 않는다.
라이선스: ACL Anthology는 2016년 이후 자료를 CC BY 4.0으로 둔다(사이트 안내). 원문 PDF의 저작권 표시는 ACL 쪽 머리말의
"(c)2026 Association for Computational Linguistics"뿐이고 저자 소속 회사의 고지는 없다.

실행: python3 -I report/crop_figures.py   (pymupdf, Pillow)
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"
OUT = ROOT / "report" / "figures"
JOBS = {
    "paper_fig4.png": (7, (118, 548, 240, 628)),   # 0-based 쪽 번호, 자를 영역(pt), 캡션 제외
    "paper_fig5.png": (7, (335, 228, 490, 372)),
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
