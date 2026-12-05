# XYEval: Agents say yes to bad advice (arXiv:2609.23939) 분석 노트

*XYEval*(Wu, Li, Tafjord, Kim, Google DeepMind, arXiv v1)의 인쇄된 표와 저자 공개 제안 문장(Apache-2.0)을 가지고 Δ 재계산, 표 16에서 복원한 짝 비교(정확 McNemar + Holm), Δ_solved의 조건부 비율 문제, 깐깐한 사용자 표의 과제 수 환산, 공개 릴리스 점검을 다시 한 자료입니다. 저자는 에이전트 출력, 점수, 판정, 평가 코드를 공개하지 않아 과제 단위 검정과 판정자 점검은 하지 못했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arxiv.org/abs/2609.23939에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 논문에 인쇄된 표의 전사값(`analysis/table_data.py`)과 저자 공개 JSON(`analysis/release_check.py`가 `data/`에서 읽음)이고 스크립트는 수 초 안에 돕니다(SciPy, 그래프는 matplotlib).
- **재현하려면** 5개 모델 x 6개 벤치마크의 평가 하네스와 API 비용이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 조작·팔·매칭, 결과, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 짝 비교 복원, Δ_solved, 깐깐한 사용자, 판정자, 공개 릴리스 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C9, 공개 데이터 대조, 논문 내부 불일치 |
| `analysis/table_data.py` | 표 전사 |
| `analysis/recount_tables.py`, `release_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p data
curl -sL https://raw.githubusercontent.com/google-deepmind/xyeval/main/xyeval_release_v1.0.json -o data/xyeval_release_v1.0.json
cd analysis
python3 -I recount_tables.py && python3 -I release_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 논문 v1(arxiv.org/abs/2609.23939v1)의 표와 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv abs 기준 CC BY 4.0이지만 PDF에 회사 저작권 고지가 있어 이 폴더에는 논문 그림을 넣지 않았고 우리가 다시 그린 그래프와 재계산 결과만 넣었습니다. 저자 데이터 저장소는 Apache-2.0이며 이 폴더에는 데이터 파일을 복사하지 않았습니다.
