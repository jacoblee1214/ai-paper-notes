# Escaping Model Collapse via Synthetic Data Verification (arXiv:2510.16657) 분석 노트

Yi, Liu, Cheng, Xu(UChicago 등, ICLR 2026 포스터)를 검증 모드로 분석한 노트입니다. 모델이 자기 합성 데이터로 재학습할 때 외부 검증기가 걸러 주면 단기 개선이 생기지만 장기에는 검증기의 지식 중심으로 수렴한다는 선형 회귀 이론(정리 3.1, 4.1)을 **몬테카를로 없이 결정적 수치**(절단 정규 모멘트의 닫힌 식, 에르미트 구적, 격자 밀도 전파)로 검산했고, 그림 3의 이론 지형과 비필터 기준선을 다시 만들고, MNIST·XSUM 실험을 공식 코드(커밋 847c90e)와 정적으로 대조했습니다. **모델 학습, 추론, 설치, 코드 실행은 하지 않았습니다.** 논문은 CC BY 4.0이고 PDF에 회사 저작권 고지가 없어 도식·차트인 그림 3, 4, 5를 출처와 함께 넣었습니다(MNIST 숫자 이미지인 그림 1은 제외). 원문 PDF와 공식 코드는 넣지 않았습니다(arxiv.org/abs/2510.16657).

## 검증 결과 (요약)

- 정리 3.1의 선도항은 정확 구적 대비 상대 오차 최대 0.48%(45개 조합)입니다. 편향 0이면 한 단계 이득은 m2²배이고 합성 표본이 m2 n0/(1 − m2²)개를 넘으면 개선입니다.
- 정리 4.1의 상계(식 7)는 45개 결정적 전파 모두에서 성립하고 고원에서 0.4% 이내로 거의 등식입니다. 증명의 ρ 표기 |(α+β)/2|는 오타이고 맞는 값은 구간 반폭 (β−α)/2입니다.
- 그림 3a의 이론 지형은 합성 800개로는 한 σ_c로 재구성되지 않지만 합성 표본 수 100–150에서는 σ_c ≈ 0.8–0.9 하나로 읽은 값이 맞습니다. 공유 오차 검증기의 고원은 ρ/(n(1−a²)), a = λ + (1−λ)ρ이며 λ ≥ 0.9에서는 실데이터보다 나쁩니다(n = 100, w = 1).
- 극한 MSE는 검증기 편향의 제곱이고 개선 조건은 편향 < 1/√n0입니다. 편향이 있으면 첫 라운드 개선 뒤 고원으로 되돌아가며(n = 100, w = 1, 편향 0.1: 0.0088 → 0.0132, 실데이터 0.01보다 나쁨), 표본 수가 발산하지 않으면 편향 0에서도 θ*에 수렴하지 않습니다.
- 그림 3a의 이론 지형은 한 σ_c로 재구성되지 않습니다(영 등고선은 σ_c 0.1–0.5, Δ = 0 쪽은 1.3–1.4를 요구). 그림 3d의 비필터 곡선은 랜덤워크 기댓값과 |z| < 1.4로 일치합니다.
- MNIST 판별기는 매 라운드 새로 학습되고 실 MNIST 60K를 보며, XSUM 검증기는 정답 요약 대비 ROUGE-1입니다. 시드는 하나(MNIST 0, XSUM 42)이고 오차 막대가 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 정리, 실험, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이 저장소 다른 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 식 9–12 검산, 한 단계 MSE, 반복 상계, 그림 3a·3d 재구성, 실험 수치 읽기 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 불일치 D1–D9 |
| `analysis/tn.py`, `tn_check.py`, `collapse_checks.py`, `fig3a_sigma_c_scan.py`, `unfiltered_walk_check.py` | 검산 스크립트 |
| `analysis/collapse_r_checks.py` | 총 생성 수와 최적 w, 공유 오차 검증기의 고원, 임계 편향 표와 그림 3a의 σ_c·n1 식별 |
| `analysis/*_results.json` | 스크립트 결과 |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/crop_figures.py`, `report/figures/` | 논문 그림 잘라내기(CC BY 4.0)와 그림 |

## 재실행

```bash
mkdir -p paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2510.16657
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/tn_check.py && python3 analysis/collapse_checks.py   # 약 80초, 275 MB
python3 analysis/fig3a_sigma_c_scan.py && python3 analysis/unfiltered_walk_check.py
python3 analysis/collapse_r_checks.py r1 && python3 analysis/collapse_r_checks.py r2 100 && python3 analysis/collapse_r_checks.py r2 800
python3 analysis/collapse_r_checks.py r3a && python3 analysis/collapse_r_checks.py r3b generated && python3 analysis/collapse_r_checks.py r3b retained
python3 analysis/make_figures.py
```

numpy, scipy, matplotlib이 필요합니다. 모든 계산은 결정적입니다. `report/crop_figures.py`만 원문 PDF가 있어야 돕니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 논문 그림(paper_fig*)은 원문에서 잘라낸 것이고 출처는 Yi 외, arXiv:2510.16657(CC BY 4.0)입니다. 이 노트의 문장과 직접 그린 그래프, 스크립트는 분석 결과입니다. 공식 코드는 라이선스 파일이 없어 정적으로만 읽었고 여기에는 넣지 않았습니다.
