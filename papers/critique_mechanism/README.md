# Decoding the Critique Mechanism in Large Reasoning Models (arXiv:2603.16331, NeurIPS 2026 포스터) 분석 노트

*Decoding the Critique Mechanism in Large Reasoning Models* (arXiv v2, 2026-05-22)를 공개된 오류 주입 데이터 점검, 논문 표 값의 산술과 Wilson 구간·독립 비율 검정, 공개 코드의 판정 로직 정적 대조로 검증한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2603.16331에서 받을 수 있습니다). 논문 그림은 차트(그림 2, 5)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **모델 추론, 활성 추출, 탐침, 조향 재실행은 하지 않았습니다.** 8B-32B 추론 모델의 GPU 실행이 필요하고, 저자는 모델 출력과 판정 결과를 공개하지 않았습니다.
- **공개 주입 데이터의 설계 점검과 논문 표 값의 재계산은 수 초에 재현됩니다** (numpy, scipy).
- **저자 코드는 실행하지 않았습니다.** 저장소(MIT)를 정적으로만 읽었고 이 노트에는 넣지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 두 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 데이터 규모, 주장과 근거 위치, v1과 v2의 차이 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 오류 주입 설계, 표 산술, 숨은 회복 규모와 판정 방식, 탐침, 조향 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조(D1-D10), 주장 판정(C1-C12) |
| `analysis/inject_design.py` | 공개 주입 데이터(jsonl)의 위치·크기·거절문 점검 |
| `analysis/recompute_tables.py` | 표 5, 6, 4, 9, 10, 12-14의 산술, Wilson, 독립 비율 검정 |
| `analysis/plot_figures.py`, `report/crop_figures.py` | 그래프 세 장, 논문 그림 두 장 자르기 |
| `report/figures/` | 우리가 그린 그래프 세 장과 논문 그림 두 장, © 저자, CC BY 4.0 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf pillow
mkdir -p paper
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2603.16331v2
git clone --depth 1 https://github.com/mail-research/lrm-critique-vectors repo   # 약 8 MB
python3 -I analysis/inject_design.py repo/data
python3 -I analysis/recompute_tables.py
python3 -I analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 아이콘 확인). 원문 PDF에 회사 저작권 고지는 없습니다.
- 논문 그림 두 장 (그림 2, 5)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2603.16331"). 그림 1은 GSM8K 문항 예시가 들어 있어 뺐습니다.
- 공식 저장소는 `github.com/mail-research/lrm-critique-vectors`(MIT)입니다. 코드는 실행하지 않았습니다.
- 모델 가중치와 xVerify는 받지 않았습니다.
