# ReAct: Synergizing Reasoning and Acting in Language Models (arXiv:2210.03629, ICLR 2023 구두) 분석 노트

*ReAct* (arXiv v3, 2023-03-10)를 표 재계산, 표본 오차 검정, 그림 벡터 읽기, 공식 저장소 정적 대조로 분석한 자료입니다. 원문 PDF와 공식 코드는 넣지 않았고 논문 그림은 차트인 그림 2와 3만 넣었습니다(논문은 arXiv CC BY 4.0이고 원문에 회사 저작권 고지가 없음). 그래프 네 장은 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 환경 실행, API 호출은 이 분석에서 하지 않았습니다.** 표 재계산과 그림 읽기는 표준 라이브러리, numpy, scipy, pymupdf로 수 초에 돕니다.
- **논문의 주 결과(PaLM-540B)는 비공개 모델이라 재현할 수 없고, 공개 코드는 GPT-3 프롬프트 코드입니다.** 환경은 실시간 Wikipedia와 외부 WebShop 서버이며 CoT-SC, 결합 규칙, 미세조정 코드는 없습니다 (`analysis/04`).
- **평가 문항별 결과가 없어 짝지은 검정은 불일치 비율을 가정해 계산했고 가정으로 표시했습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 2, 3 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 주장 A1–A9, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 표 1 문항 수 검사와 표본 오차, 표 2·3·4 재계산, 그림 2·3 값 읽기, 하위 표본 구성 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조(D1–D10), 주장 검증(C1–C13) |
| `analysis/verify_tables.py`, `verify_tables_results.json` | 표 재계산과 검정 (scipy) |
| `analysis/read_fig_curves.py`, `fig_values.json` | 그림 2, 3의 곡선·막대 값을 PDF 벡터에서 읽음 (pymupdf, 원문 PDF 필요) |
| `analysis/prompt_check.py`, `prompt_check_results.json` | 공식 프롬프트 파일 대 논문 설명 (공식 저장소 clone 필요) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 2, 3 자르기 |
| `report/figures/` | 그래프 네 장과 논문 그림 두 장 |

## 재실행

```bash
curl -sL https://arxiv.org/pdf/2210.03629v3 -o paper/paper.pdf
git clone --depth 1 https://github.com/ysymyth/ReAct repo   # 커밋 6bdb3a1
python3 -I analysis/read_fig_curves.py && python3 -I analysis/verify_tables.py
python3 -I analysis/prompt_check.py && python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 올라 있습니다. 논문 그림은 차트 두 장(그림 2, 3)만 넣었습니다.
- 공식 코드 `github.com/ysymyth/ReAct` (MIT, 커밋 6bdb3a1)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다.
- 가중치, 데이터셋, 환경은 받지 않았습니다(저장소의 데이터 파일은 공식 clone 안의 것을 읽었습니다).
