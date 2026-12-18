# Large Language Models are not Fair Evaluators (arXiv:2305.17926) 분석 노트

*Large Language Models are not Fair Evaluators*(Wang 외, ACL 2024 본회의)를 표의 인쇄 수치와 저자가 공개한 사람 최종 라벨 80개로 점검한 자료입니다. 표 2의 승률·충돌률(k/80 복원, Wilson 구간, 순서 효과 부호 검정), 표 4·5의 일관성(κ와 정확도), 항상-ChatGPT 상수 바닥, 방법 간 차이의 짝 검정 가능 범위, 사람 3명의 문항 구조(만장일치 하한, Fleiss κ 범위), HITLC의 기계적 이득과 비용 산술, 공식 코드와의 정적 대조를 담았습니다. **모델 호출, 시뮬레이션, 코드 실행, 설치는 하지 않았습니다.** 그림은 모두 직접 그린 것이고 논문 그림과 원문 PDF는 넣지 않았습니다. 원문은 aclanthology.org/2024.acl-long.511/ 에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과 위치, 한계, arXiv v1·v2·Anthology 판 차이 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 논문과 코드 차이 D1-D9, 주장 검증 C1-C7 |
| `analysis/*.py`, `*_results.json` | 재계산 스크립트와 결과(집계만, 라벨 원문 없음) |
| `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone --depth 1 https://github.com/i-Eval/FairEval repo
mkdir -p data && cp repo/review/review_gpt35_vicuna-13b_human.txt data/human_labels.txt
python3 -I analysis/table_checks.py data/human_labels.txt
python3 -I analysis/data_checks.py repo
python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 1초 미만이고 메모리는 약 12 MB입니다(numpy 없이 표준 라이브러리, 그림은 matplotlib). 저자 저장소에는 라이선스 파일이 없어 데이터와 코드를 이 폴더에 넣지 않았습니다.

## 출처와 라이선스

논문은 ACL 2024 논문집(Anthology 목록 페이지 CC BY 4.0 표기, 분석한 PDF에는 ©2024 ACL 표기)이고 arXiv 라이선스는 비독점 배포입니다. 이 폴더의 분석과 스크립트는 공개 수치를 다시 계산한 것입니다.
