# Verification Trap (arXiv:2610.05170, EMNLP 2026) 분석 노트

*Verification Trap*(Anthology 판, 25쪽)의 인쇄된 표를 전사해 항등식, 선택기 기준선(무작위·오라클 대비), 통계, 완화책의 과제 수 환산을 다시 계산한 자료입니다. 코드와 후보 풀이 공개되어 있지 않아 쌍체 검정은 하지 못했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 aclanthology.org/2026.emnlp-main.157 또는 arXiv:2610.05170에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 논문에 인쇄된 표의 전사값(`analysis/table_data.py`)이고 스크립트는 표준 라이브러리만 써서 1초 안에 돕니다(그래프만 matplotlib).
- **코드, 후보 풀, 검증기 테스트는 공개되어 있지 않습니다**(논문 §S6). 그래서 문항별 쌍체 검정과 부트스트랩은 하지 못했고 인쇄값의 근사와 상·하한만 있습니다.
- **재현하려면** 6.7B-32B 모델로 11셀 x 64표본 생성과 검증기, GPT-4o-mini 감사자 호출이 필요합니다(GPU 필요).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 지표, 결과, 판본, 주장 C1-C9 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 항등식, 분해, 선택기 기준선, 통계, 메커니즘, 예측기, 완화책, 독립 검증기 대조, 전제 타당성 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C9, 논문 내부 불일치 I1-I8 |
| `analysis/table_data.py` | 표 1 전사 |
| `analysis/recount_tables.py`, `selection_lift.py`, `significance_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://aclanthology.org/2026.emnlp-main.157.pdf -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
cd analysis
python3 -I recount_tables.py && python3 -I selection_lift.py && python3 -I significance_check.py
python3 -I plot_figures.py
```

표 1의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
