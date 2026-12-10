# Benchmarks Are Not Atomic (BenchHub, arXiv:2506.00482) 분석 노트

*Benchmarks Are Not Atomic: Composition-Aware LLM Evaluation using BenchHub*(Kim 외, NeurIPS 2026 E&D 포스터)의 문항 수 회계, 분류기 신뢰도, 범주별 순위, 표집 전략, 맞춤 평가, 오염 모의, 한국어 추출을 **논문의 인쇄된 표를 다시 계산**해 검증한 자료입니다. 문항별 모델 응답이 공개되어 있지 않아 표 19·20의 소수점에서 칸별 문항 수를 역산해 표본 오차를 어림했고, 공식 저장소(github.com/rladmstn1714/BenchHub, 커밋 be63b43)는 정적으로만 읽었습니다. **모델 호출, 학습, 시뮬레이션, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v2(2026-10-12)이고 v1은 다른 제목의 논문입니다. 논문은 CC BY 4.0이라 그림 5, 6, 7(차트)을 출처를 밝혀 실었습니다. 원문은 arxiv.org/abs/2506.00482(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 관찰 5개, 판본 v1 대 v2, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 이 저장소 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 문항 수 회계, 분류기 신뢰도, 범주별 순위, 표집 전략, 맞춤 평가, 오염 모의, 한국어 추출 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D7, 주장 검증 C1-C10 |
| `analysis/extract_tables.py`, `table_data.json` | 원문 텍스트에서 표 7, 8, 17-23을 읽어 JSON으로 저장 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/code_check.py`, `code_check_results.json` | 공식 로더의 주제 필터 한 줄을 HF 헤더 표본에서 시험 |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프와 원문 그림 크롭 |

## 재실행

원문 PDF를 `paper/paper.pdf`에 받고(`curl -sL https://arxiv.org/pdf/2506.00482v2 -o paper/paper.pdf`) 텍스트로 바꾼 뒤 실행합니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pdftotext -layout paper/paper.pdf paper/paper.txt
python3 -I analysis/extract_tables.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
python3 -I report/crop_figures.py
```

`analysis/code_check.py`는 HF 한국어 데이터의 앞 2 MB(`curl -sL -r 0-2000000 https://huggingface.co/datasets/BenchHub/BenchHub-Ko/resolve/main/data.jsonl -o data/ko_head.jsonl`)가 필요합니다. 스크립트는 CPU에서 각 수 초이고 메모리는 약 15 MB 이하입니다(numpy, scipy, matplotlib, pymupdf 필요). 시뮬레이션은 없어 시드가 필요하지 않습니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 코드에는 라이선스 파일이 없어 이 폴더에 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 인쇄된 표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
