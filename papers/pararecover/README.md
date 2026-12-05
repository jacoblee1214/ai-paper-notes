# ParaRecover (arXiv:2609.12345, EMNLP 2026) 분석 노트

*ParaRecover*(Anthology 판, 18쪽)의 공개 데이터 4개 파일(70 MB)을 다시 세고 표 2-8을 재계산하고 공개 코드를 정적으로 대조한 자료입니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 aclanthology.org/2026.emnlp-main.975 또는 arXiv:2609.12345에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 공개 JSONL과 논문에 인쇄된 표이고 스크립트는 표준 라이브러리만 써서 1초 안에 돕니다(그래프만 matplotlib).
- **공개 데이터에는 모델 응답, 판정 점수, 판정자 주석이 없습니다.** 그래서 모델 간 비교의 통계 검정은 가정 기반 민감도만 계산했고, 진단과 복구의 조건부 분해는 하지 못했습니다.
- **재현하려면** 17개 모델 API 호출과 판정자 호출, DPO 재학습에는 GPU가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 구성, 채점, 결과, 판본 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 데이터 재집계, 표 전사 정합, 진단·복구 분리, 순위 구별 가능성, 판정자, DPO |
| `analysis/04_code_verification.md` | 논문 대 코드 D1-D8, 주장 검증 C1-C12 |
| `analysis/*.py`, `analysis/*_results.json` | 재집계·재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
mkdir -p paper data/LEVEL-1 data/LEVEL-2
curl -sL https://aclanthology.org/2026.emnlp-main.975.pdf -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
B=https://raw.githubusercontent.com/gbw206/ParaRecover/24eadb96f6460317d4203522e1d3958a03dfa2bf/data
for f in LEVEL-1/LEVEL-1_augmented LEVEL-1/LEVEL-1_real_rollout LEVEL-2/LEVEL-2_augmented LEVEL-2/LEVEL-2_real_rollout; do curl -sL $B/$f.jsonl -o data/$f.jsonl; done
cd analysis
python3 -I recount_data.py && python3 -I recount_tables.py && python3 -I difficulty_stats.py && python3 -I recompute_tables.py
python3 -I plot_figures.py
```

표 2-4의 입력은 `recompute_tables.py`에 전사되어 있고 `paper/paper.txt`와 기계적으로 대조합니다(표 2 17행, 표 3-4 28행 일치).

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs, ACL Anthology)입니다. 공식 저장소는 MIT입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
