# SOAP: Improving and Stabilizing Shampoo using Adam (arXiv:2409.11321) 분석 노트

Vyas 외(ICLR 2025 포스터)의 SOAP를 검증 모드로 분석한 노트입니다. 식과 알고리즘은 작은 행렬의 **결정적 산술**로 검산했고, 논문 그림 1·2·3·4·5·7의 값은 **PDF 벡터 도형에서 읽어** 효율 이득을 다시 계산했으며, 공식 코드(nikhilvyas/SOAP, MIT, 커밋 a1e5535)는 정적으로 읽은 뒤 **갱신을 10회 호출 실행**해 numpy 옮김과 대조했습니다(float64에서 상대 차이 6.8e-7이고, 공식 코드는 고유분해를 float32로 계산). **모델 학습, 표본 추출 시뮬레이션, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문의 arXiv 라이선스는 비독점 배포(CC BY 아님)라 논문 그림은 넣지 않았고, 그림에서 읽은 값으로 직접 다시 그린 차트만 넣었습니다. 원문 PDF와 공식 코드는 넣지 않았습니다(arxiv.org/abs/2409.11321).

## 검증 결과 (요약)

- 지수 1/2 Shampoo = 고유기저의 Adafactor(주장 1)는 유한 데이터셋의 정확한 기댓값에서 최대 4.4e-15로 성립하고 고윳값이 겹쳐도 성립합니다. 실험의 Shampoo(인자별 지수 -0.4, Adam 접목)는 이 Shampoo가 아니며 같은 데이터에서 지수 0.4는 코사인 0.989, 1/4은 0.898입니다. SOAP는 회전 등변성이 있고(1.8e-15) Adam은 없습니다(1.23).
- 그림 2에서 읽은 점으로 효율 이득이 재현됩니다. 2M 배치에서 AdamW 대비 단계 50.0%(360m)·43.5%(660m), 벽시계 48.0%·38.0%이고 a + bN^(-β) 재적합과 0.005 이내입니다. 256k 배치는 28%·17%입니다. 모든 곡선이 시드 1개이고 360m 교차점은 자료 가장자리입니다.
- 조정 예산(부록 A.1)은 360m 2M에서 SOAP 7회, AdamW 25회, Shampoo 37회입니다. 격자는 반 십진단위이고 SOAP에만 학습 길이별 재탐색이 있습니다.
- 기본 SOAP의 상태 메모리는 AdamW의 3.1배이고 AdamW보다 작은 변형은 공식 코드에 없습니다. §7.3 식의 m³ + n³ 항은 MLP에서 1.75배 과대입니다. 측정 오버헤드(3.8%, 9.5%, 15.7%)는 FLOP 비(0.22-2.1%)에 하나의 상수를 곱해 설명되지 않습니다. "비임베딩 파라미터 수"는 302M·571M이라 "360m·660m"이 아닙니다.
- 공식 코드는 첫 호출에서 갱신을 건너뛰고, 기저가 바뀔 때 V를 회전하지 않고 재배열만 하며, ε·편향 보정 위치가 표준 Adam과 다릅니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 그림 값 재계산, 비용 산술 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D12, 주장 검증 C1-C19 |
| `analysis/soap_checks.py`, `soap_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/read_figs.py`, `fig_reads.json` | 논문 그림 값을 PDF 벡터에서 읽는 스크립트와 결과 |
| `analysis/efficiency_refit.py`, `efficiency_refit_results.json` | 효율 이득 재적합 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 4장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1 python3 analysis/soap_checks.py
PYTHONDONTWRITEBYTECODE=1 python3 analysis/efficiency_refit.py && PYTHONDONTWRITEBYTECODE=1 python3 analysis/plot_figs.py
```

검산은 CPU에서 수 초이고 메모리는 수십 MB입니다(numpy, scipy, matplotlib 필요). `analysis/read_figs.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다(pymupdf).

## 출처와 라이선스

논문은 arXiv.org 비독점 배포 라이선스입니다. 인용한 후속 문헌(arXiv:2509.02046, 2512.05620, 2510.25000, 2506.03595, 2506.07254, 2510.09378)은 초록 수준으로만 읽었습니다. 그림에서 읽은 값의 읽기 오차는 손실 단위 약 0.0005입니다.
