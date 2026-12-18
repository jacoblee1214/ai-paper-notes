# Preregistering NLP research (arXiv:2103.06944, NAACL 2021) 분석 노트

*Preregistering NLP research* (van Miltenburg, van der Lee, Krahmer, NAACL 2021 본회의, ACL Anthology 2021.naacl-main.51)를 주장 검증 12개와 부록 양식 문구 대조로 검토한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (Anthology 또는 arXiv:2103.06944에서 받을 수 있습니다). 코드 실행, 모델 호출, 시뮬레이션은 하지 않았습니다.

## 검증 결과 (요약)

- 이점 주장(탐색·확증 구분, 출판 편향 회피, 낭비 감소, 오버헤드가 작음)은 다른 분야 문헌의 인용과 저자 경험이고 NLP에서 측정된 효과는 없습니다. 주장 12개: 지지(논리) 4, 증거 없음 4, 시점 의존 2, 부분 지지 1, 부분 반박 1.
- 부록 양식 90문항 중 NLP 공학 실험 양식 A.3(15문항)은 표본 크기와 제외 규칙을 묻지 않고 명시적 통계 검정 문항이 없습니다.
- 9개 양식 어디에도 시드·반복 수·튜닝 예산·기준 모델·다중 비교 문항이 없습니다.
- 시점 증거는 제3자 타임스탬프에만 의존하고 해시·버전 관리 동결은 논하지 않습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 한 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 하지 않는 것, 판본 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 공식 자료 표 |
| `analysis/03_analysis.md` | 양식 범위 대조, 질문 수, 용어 점검, 가족 오류율 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12 |
| `analysis/recompute_forms.py`, `recompute_forms_results.json` | 대조와 계산 (표준 라이브러리만) |
| `analysis/plot_figures.py` | 그래프 생성 (matplotlib) |

## 재실행

`recompute_forms.py`는 논문 텍스트(`paper/paper.txt`, Anthology PDF를 `pdftotext -layout`으로 변환한 것)를 읽습니다. 이 폴더에는 논문 원문을 넣지 않았으므로 아래처럼 받아 변환한 뒤 실행합니다.

```bash
mkdir -p paper
curl -sL -o paper/paper.pdf https://aclanthology.org/2021.naacl-main.51.pdf
pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute_forms.py
python3 analysis/plot_figures.py               # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv abs 페이지 확인). 분석한 Anthology PDF에는 "©2021 Association for Computational Linguistics" 표기가 있어 논문 그림은 넣지 않았습니다(논문에 그림은 없고 표 세 개입니다). 우리가 그린 그래프 한 장만 있습니다.
