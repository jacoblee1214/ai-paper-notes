# Scaling Exponents Across Parameterizations and Optimizers (arXiv:2407.05872) 분석 노트

Everett 외(ICML 2024 포스터)의 폭 스케일링 매개변수화·학습률 지수 논문을 검증 모드로 분석한 노트입니다. 표 1의 지수를 부록 B 제약식에서 **전수 탐색으로 재유도**하고, 공개 표(3·E1·C3)를 **재계산**하고, 갱신 **한 스텝 토이**로 확인했으며, 제3자 Adam-atan2 구현(lucidrains, MIT, 커밋 60ba571)은 정적으로 읽은 뒤 옵티마이저를 10스텝 실행해 numpy 규칙과 대조했습니다(갱신 차이 8e-16 이하). **모델 학습, 표본 추출 시뮬레이션, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식·차트 그림 3·4·7을 출처와 함께 넣었습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2407.05872).

## 검증 결과 (요약)

- 표 1의 학습률 지수 72칸은 부록 B 제약식에서 전부 재유도됩니다. 부록 B.13·표 2의 SGD 항 max는 min이어야 하고(max로는 SGD 0/8) SGD 무정렬 μP·MFP는 극소점이 3개라 선택 규칙이 필요합니다. 선행 가정(ω_{L+1} = 1)에서 STP·NTK는 특징 학습이 불가능하고 완화하면 12개 조합 모두 가능합니다.
- Adam에서 STP가 μP보다 낫다는 결과는 6개 크기에서 일관됩니다(격차 0.017-0.029, 곡선 적합 잔차 SD 0.0035 기준 26.8B 7.7 SD). "15.3B STP가 26.8B μP보다 낫다"는 0.005(1.4 SD)이고 시드는 0개입니다. SGD 표는 잡음이 커서(같은 설정 반복 차이 0.326) 해석할 수 없습니다.
- 전이는 STP·NTK·μP(지수 −0.05, −0.02, −0.06, 7옥타브에서 0.75-0.91배)에서 지지되고 MFP(+0.26, 3.5배)는 부분적입니다. 표 C3 상수 비의 동치류 검산은 STP→NTK 6/8, μP→MFP 1/8입니다.
- 논문이 완화한 ω_{L+1} = 1/2는 측정되지 않았고 우리 토이의 첫 스텝(배치 1)에서는 ω_R ≈ 1입니다(STP·NTK logit n^0.48). 정렬 비율은 고정 정렬 강도에서도 유한 폭과 함께 오릅니다(0.57 → 0.74).
- Adam-atan2는 크기 불변이지만(편차 3.3e-16) 손실 이득은 ε = 1e-15와 구별되지 않고, a = b = 1의 유효 학습률은 첫 스텝 π/4, 평형 0.86-0.96입니다. Adam+PS의 MFP는 μP보다 0.05 나쁩니다.
- 모든 실험이 파라미터당 토큰 0.24-5.9(20의 1.2%), 가중치 감쇠 없음, 시드 없음 조건입니다. 표 3의 SGD + MFP 한 칸(4.092)은 표 E1(4.131)과 다릅니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 제약식 재유도, 표 재계산, 토이, atan2 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 제3자 구현 대조 D1-D4 |
| `analysis/exponent_solver.py` | 표 1 재유도 (표준 라이브러리) |
| `analysis/read_tables.py`, `tables.json` | PDF에서 표 E1·C3·3 읽기(원문 PDF와 pdftotext 필요), 읽은 값 |
| `analysis/table_checks.py` | 표 재계산, 잡음 추정, 동치류 (numpy) |
| `analysis/toy_checks.py` | 초기 기울기, 한 스텝, 정렬 비율, atan2 (numpy, 최대 약 650 MB) |
| `analysis/plot_figs.py`, `report/crop_figures.py` | 직접 그린 그래프, 논문 그림 자르기(원문 PDF 필요) |
| `report/figures/` | 논문 그림 3·4·7(CC BY 4.0)과 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
PYTHONDONTWRITEBYTECODE=1 python3 exponent_solver.py
PYTHONDONTWRITEBYTECODE=1 python3 table_checks.py     # tables.json 사용
PYTHONDONTWRITEBYTECODE=1 python3 toy_checks.py
PYTHONDONTWRITEBYTECODE=1 python3 plot_figs.py        # matplotlib
```

`read_tables.py`와 `report/crop_figures.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다.

## 출처와 라이선스

논문은 CC BY 4.0(Everett 외, arXiv:2407.05872)이고 그림 3·4·7은 원문 10, 11, 17쪽에서 잘랐습니다. 인용한 후속 문헌(arXiv:2404.05728, 2510.19093, 2310.17813, 2309.14322)은 초록 수준으로만 읽었습니다. 표 C3·E1의 값은 PDF에서 읽은 논문 값입니다.
