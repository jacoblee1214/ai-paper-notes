# Déjà View: Looping Transformers for Multi-View 3D Reconstruction (arXiv:2605.30215) 분석 노트

Burzio, Fischer 외(NeurIPS 2026 구두)를 검증 모드로 분석한 노트입니다. 공식 코드(nv-tlabs/dvlt, 커밋 d9f1c0c)는 정적으로만 읽었고 **모델 추론, 가중치·자료 다운로드, 코드 실행, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 차트인 논문 그림 3, 5, 7, 8을 출처와 함께 넣었고 나머지는 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2605.30215).

## 검증 결과 (요약)

- 공식 코드 구조를 센 매개변수는 117,081,667개로 표 3의 117M과 +0.07%, 체크포인트 크기와 -0.009%입니다. 표 3의 75.9 TFLOPs는 24장 504x504에서 75.96으로 맞고, 표 1-2의 평균으로 표 3을 다시 계산하면 아홉 방법이 +-0.06 안에서 일치합니다.
- 10.7배 매개변수 감소 중 반복의 몫은 51.8%이고 같은 폭 독립 블록 변형 대비는 2.8배입니다. 반복은 계산량을 줄이지 않습니다(DA3-L 대비 매개변수 1/3, FLOPs 1.06배).
- 그림 7에서 읽은 값으로 K=12는 계산량 79%에서 AUC@30의 99.5%, K=8은 58%에서 96.5%(AUC@3는 76%)입니다. 학습 범위 밖은 급락하고 하한 K=8은 학습에서 0.39%만 뽑힙니다.
- 공유 대 독립 비교는 학습 K가 다르고(고정 16 대 평균 13.3, 추정) 시드 1개입니다. 잔차 게이트 한 단계(+0.6 IR)는 실행 SD가 0.15점 이하여야 검출됩니다.
- 방향 정련: cos의 1 수렴은 자명하고 그림 3b에서 읽은 절대 갱신은 k >= 8에서 평평합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, v1에서 v3 변경 |
| `analysis/02_prior_work.md` | 계보, 대안, 자료 표 |
| `analysis/03_analysis.md` | 산술, K별 정확도 표, 표 재계산, 표본 오차 |
| `analysis/04_code_verification.md` | 논문과 코드 대조 M1-M12, D1-D14, 주장 C1-C14 |
| `analysis/deja_checks.py`, `deja_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/r2_extract_figs.py` | 그림 3(b), 7, 8을 PDF 벡터 경로에서 읽는 스크립트(논문 PDF는 포함하지 않음)와 결과 |
| `analysis/a3_pi3_row_check.py` | 표 3의 Pi3 행(매개변수, FLOPs) 대조 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 3, 5, 7, 8과 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/deja_checks.py && python3 analysis/plot_figs.py
```

검산은 CPU에서 1초 안팎이고 메모리는 약 13 MB입니다(numpy, matplotlib). 그림 3, 7에서 읽은 값은 오차 약 3%입니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 코드는 Apache-2.0이 주이고 가중치는 NVIDIA 비상업 라이선스입니다. 표본 수와 시드 정보는 논문에 없어 민감도로만 다뤘습니다.
