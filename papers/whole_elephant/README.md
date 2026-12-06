# TraceElephant (arXiv:2604.22708, ACL 2026) 분석 노트

*Seeing the Whole Elephant: A Benchmark for Failure Attribution in LLM-based Multi-Agent Systems*(ACL Anthology 판, 18쪽)의 표 1-3을 전사해 분모와 평균 방식, 에이전트 수준의 최빈 유형 상수 기준선, 단계 수준의 상수 단계 기준선(그림 6 막대 읽기 근사), 방법 간 차이의 표본 오차(쌍 불일치율 민감도 McNemar, Holm), 관측 절제의 절대·상대 차이를 다시 계산하고, 공식 코드의 채점·폴백·샘플링 설정을 정적으로 읽어 논문과 대조한 자료입니다. 데이터(597 MB)는 받지 않았고 모델 호출과 실행은 하지 않았습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 `https://aclanthology.org/2026.acl-long.912/`(또는 arXiv:2604.22708)에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치, 데이터 다운로드는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 그림 4·6에서 눈으로 읽은 값이고 스크립트는 numpy 없이 표준 라이브러리와 matplotlib만으로 수 초 안에 돕니다.
- **궤적별 예측이 공개되어 있지 않습니다.** 짝지은 검정과 부트스트랩은 하지 못했고 쌍 불일치율 민감도로 대신했습니다. 그림에서 읽은 값은 근사입니다.
- **재현하려면** 데이터 `data.zip`(597 MB)과 LLM API가 필요합니다. 공개 코드는 프롬프트 3종 방법만 담고 있어 표 2의 에이전트 방법 열은 재현되지 않습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 차이, 문제, 정답 구성, 평가 설계, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 분모, 평균 방식, 기준선, 검정, 절제, 라벨 신뢰도 |
| `analysis/04_code_verification.md` | 공식 코드 대조 D1-D11 |
| `analysis/table_data.py`, `recount_tables.py`, `significance_check.py`, `substring_effect.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
cd analysis
python3 -I recount_tables.py && python3 -I significance_check.py && python3 -I substring_effect.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 논문 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
