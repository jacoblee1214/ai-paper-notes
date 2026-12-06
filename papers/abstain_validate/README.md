# Abstain and Validate: A Dual-LLM Policy for Reducing Noise in Agentic Program Repair (arXiv:2510.03217, ICSE 2026 SEIP) 분석 노트

Google의 에이전트형 프로그램 수리에서 개발자에게 보이는 패치를 줄이는 두 정책(버그 기권, 패치 검증)의 수치를 다시 계산한 자료입니다. 코드와 데이터가 사내 자료라 공개되지 않아, 본문·그림 범례·표 4·표 2에 인쇄된 값에서 정수 복원, 무작위 기권 대비 초기하 검정, 깔때기의 Wilson 구간과 Holm, 표 4에서 혼동행렬 복원, 헤드라인 산술을 계산했습니다. 논문은 CC BY 4.0이지만 이 폴더의 그래프는 모두 우리가 인쇄된 값에서 다시 그렸고 원문 PDF는 넣지 않았습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문에서 옮긴 값이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **사내 데이터라 재현할 수 없습니다.** 프롬프트 전문(논문 부록 B, C)만 공개되어 있어 프롬프트 수준의 재구현은 가능하나 데이터가 없습니다. 모든 검토는 인쇄된 값에서 했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 두 정책(입력·모델·결정 방식), 데이터, 결과, 주장 목록, 판본 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안 비교, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 정수 복원, 무작위 기권 대비, 깔때기 구간·Holm, 표 4 혼동행렬, 재현율 삼각 측량, NPE·sanitizer, 라벨 점검, 헤드라인 산술 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C10 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 본문·표 4·그림 범례에서 옮긴 값)입니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0입니다(출처: Cambronero 외, arXiv:2510.03217). 이 폴더에는 우리가 다시 그린 그래프만 넣었고 원문 PDF와 논문 그림은 넣지 않았습니다.
