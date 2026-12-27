# CoTracker (arXiv:2307.07635, ECCV 2024) 분석 노트

*CoTracker: It is Better to Track Together* (arXiv v3, 2024-10-01)를 표 재계산, 논문 판(v1, v2, v3) 간 수치 비교, 영상 수 기준 표본 오차 민감도, 트랙 수 N에 따른 어텐션 계산량·메모리 근사, 파라미터 수와 공개 체크포인트 파일 크기 대조, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(논문은 arXiv에 CC BY-NC-ND 4.0으로 올라 있음. arXiv:2307.07635에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 학습, 체크포인트·데이터셋 다운로드는 하지 않았습니다.** 논문 v3(CoTracker2)의 학습 코드는 공식 저장소에 없습니다 (`analysis/04`).
- **영상별 결과가 공개되어 있지 않아** 표본 오차는 영상 단위 짝지음 차이의 표준편차 가정 민감도입니다 (`analysis/03` §4.2).
- **재계산은 모두 CPU로 수 초입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속, GitHub·자료 표(라이선스) |
| `analysis/03_analysis.md` | 구조 검산, 표 재계산과 판 비교, 프록시와 N, 지원 점 절제와 표본 오차, 가림 주장의 근거 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조(D1–D11), 주장 검증(C1–C9) |
| `analysis/arch_cost.py` | 파라미터, 체크포인트 크기 대조, 계산량·메모리 근사 (표준 라이브러리) |
| `analysis/verify_tables.py` | 표 재계산, 판 간 비교, 표본 오차 민감도 (표준 라이브러리) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
pip install matplotlib
cd analysis && python3 arch_cost.py && python3 verify_tables.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY-NC-ND 4.0으로 올라 있어 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/facebookresearch/co-tracker`는 CC BY-NC 4.0(비상업)이고 가중치(HF 카드)도 cc-by-nc-4.0입니다. 읽기만 했고 이 폴더에 코드를 넣지 않았습니다. 대조한 판: `v1.0` 태그 `8d364031`, 브랜치 `cotracker2v1_release` `397836a`, `main` `82e02e8`.
