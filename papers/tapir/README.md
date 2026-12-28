# TAPIR (arXiv:2306.08637, ICCV 2023) 분석 노트

*TAPIR: Tracking Any Point with per-frame Initialization and temporal Refinement* (arXiv v2, 2023-08-30)를 TAP-Vid 지표 정의의 공식 평가 코드 대조와 전수 열거, 프레임별 초기화와 시간 정제의 계산량·파라미터 산술, 표 내부 일관성, 영상 수 기준 표본 오차 민감도, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(논문은 arXiv에 비독점 배포 라이선스로 올라 있음. arXiv:2306.08637에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 학습, 체크포인트·데이터셋 다운로드는 하지 않았습니다.** 논문 주 모델(TSM-ResNet)의 학습 코드와 Panning MOVi-E 생성 스크립트는 공식 저장소에 없습니다 (`analysis/04`).
- **영상별 결과가 공개되어 있지 않아** 표본 오차는 영상 단위 짝지음 차이의 표준편차 가정 민감도입니다 (`analysis/03` §7).
- **재계산은 모두 CPU로 수 초입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, GitHub·자료 표(라이선스) |
| `analysis/03_analysis.md` | 지표 정의 검산, 계산량·파라미터 수, 표 일관성, 기준선 조건, 격차 분해, 표본 오차 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조(D1–D9), 주장 검증(C1–C15) |
| `analysis/tapir_checks.py` | 재계산(표준 라이브러리), 결과는 `tapir_checks_results.json` |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
pip install matplotlib
cd analysis && python3 tapir_checks.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스(CC 아님)로 올라 있어 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/google-deepmind/tapnet`은 Apache-2.0이고 체크포인트도 README가 Apache 2.0이라고 적습니다. 읽기만 했고 이 폴더에 코드를 넣지 않았습니다. 대조한 판: `ceedd60`.
