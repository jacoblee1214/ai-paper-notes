# The Consistency Dilemma in LLMs (arXiv:2606.30653, ICML 2026 포스터) 분석 노트

*The Consistency Dilemma in LLMs: Generator-Evaluator Agreement and Vulnerability to Mistakes* (arXiv v1, 2026-06-16)를 저자 공개 집계와 원시 응답의 재계산, 군집 9개에서의 추론, 순열 검정, 평가 질문 극성 분석으로 검증한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2606.30653에서 받을 수 있습니다). 논문 그림은 도식(그림 1)과 차트(그림 4)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **모델 재실행은 하지 않았습니다.** 모델 API 호출이 필요하고 저자는 Gemini 3 응답을 공개하지 않았습니다.
- **공개 집계와 원시 응답의 재계산, 군집 추론, 순열 검정은 수 초에서 수십 초에 재현됩니다** (numpy, scipy).
- **저자 코드는 실행하지 않았습니다.** 저장소를 정적으로만 읽었고 LICENSE가 없어 코드와 데이터를 이 노트에 넣지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 두 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 지표 정의, 검사 12개와 극성, 파이프라인, 의료 사례, 주장과 근거 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 1 재현, 표본 구성, 관문 감사, 표 10 재현과 군집 9개 추론, 모델 수준 상관, 측정 잡음, 극성 토이 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드·데이터 대조(D1-D8), 주장 판정(C1-C11) |
| `analysis/extract_instances.py` | 원시 응답 JSON에서 점수 행을 CSV로 추출 |
| `analysis/recompute_table1.py`, `check_table8.py` | 표 1·8, 표본 구성, 극성 토이 |
| `analysis/gate_audit.py` | 관문과 공통 질문 감사 |
| `analysis/regression_check.py` | 표 10 재현, 군집 9개 추론, 모델 수준 상관, 측정 잡음 |
| `analysis/plot_figures.py`, `report/crop_figures.py` | 그래프 세 장, 논문 그림 두 장 자르기 |
| `report/figures/` | 우리가 그린 그래프 세 장과 논문 그림 두 장, © 저자, CC BY 4.0 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf pillow
mkdir -p paper data
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2606.30653v1
git clone --depth 1 https://github.com/MarinaMancoridis/ConsistencyDilemma repo   # 약 240 MB (원시 응답 약 146 MB 포함)
python3 -I analysis/extract_instances.py
python3 -I analysis/recompute_table1.py
python3 -I analysis/check_table8.py
python3 -I analysis/gate_audit.py
python3 -I analysis/regression_check.py
python3 -I analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 아이콘 확인). 원문 PDF의 "Copyright 2026 by the author(s)"는 ICML 양식의 저자 표기이고 회사 저작권 고지는 없습니다.
- 논문 그림 두 장 (그림 1, 4)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2606.30653").
- 공식 저장소는 `github.com/MarinaMancoridis/ConsistencyDilemma`이고 LICENSE가 없습니다. 이 노트에는 그 코드와 데이터를 넣지 않았고, 코드는 실행하지 않았습니다.
- 가중치는 받지 않았습니다.
