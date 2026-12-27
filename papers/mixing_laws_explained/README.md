# Explaining Data Mixing Scaling Laws (arXiv:2606.08167) 분석 노트

Dai, Zheng(ICML 2026 포스터)를 검증 모드로 분석한 노트입니다. 논문의 식 1·2, 명제 4.2, 정리 D.9·D.12·D.13·D.19의 구성 요소를 닫힌 식, 결정적 격자, 이산 합, 중심 차분으로 검산하고, 저자가 공개한 17도메인 Pile 자료(62개 혼합)에 식 1·3과 기준선을 직접 다시 맞췄으며 저자 코드를 정적으로 대조했습니다. **모델 학습, 추론, 표본 추출, 설치, 데이터·가중치 다운로드는 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 모든 그림을 직접 그렸습니다(그림 2는 막대 라벨 값으로 다시 그림). 원문 PDF와 저자 자료(CSV, 라이선스 불명)는 넣지 않았습니다(arxiv.org/abs/2606.08167).

## 검증 결과 (요약)

- 식 2의 h* = w(격자 1,176점), 명제 4.2의 그래디언트(중심 차분과 1.3e-7), 정리 D.9의 간격(상한의 0.33배 이하), 편향 Gamma 식(차이는 잘린 꼬리 6.3e-4)은 재계산하면 맞습니다. 부록 E의 중간 식에는 γ_i 표기 오류가 있습니다(최종식은 맞음).
- §4.2의 근사 닫힌 식은 b_i가 다르면 부정확하고(오차 0.74–2.9e3), 가정 D.18의 "A(h)는 8 이상 9 이하"는 α가 1과 3 사이일 때 60점 중 3점에서만 성립합니다. 정리 4.1의 "잡음" 항은 라벨 잡음이 아니라 유한 스텝 수렴 오차(편향)입니다.
- 표 2의 식 1(2.064%)과 식 3(1.533%)은 재현되지만(2.068%, 1.61%) 코드상 검증 분할과 평가 항목이 다릅니다. 같은 항목(h > 0)에서 식 1은 1.52–1.68%이고 5겹 교차 검증은 식 1 1.82 ± 0.64%, 식 3 2.07 ± 0.75%입니다.
- 62개 전부 leave-one-out(h > 0 항목)에서 식 1 1.79%, 식 3 1.84%(접힘별 차이 −0.04%p, t = −0.46)로 식 3이 낫다는 증거가 없고, 이론의 모수 묶음(c = 1/b, a = b/(b+1))을 부과하면 3.31%로 1.47%p 나빠집니다(시작점 6개로 다시 맞춰도 같은 훈련 손실에 닿아 최적화 부족이 아님). 모든 항목 기준 식 1은 2.30%이고 식 3은 h = 0에서 발산합니다.
- 7도메인 SlimPajama의 122M/10B 적합을 공개 손실로 937M·1.235B에 외삽하면 절대 손실 MRE가 13–15%(같은 규모 0.95%)이고 혼합 간 순위만 도메인 안 스피어만 0.73–0.78로 유지됩니다.
- 표 2의 Exponential(6.99%)과 RegMix(6.48%)는 도메인 평균 예측기(6.8–8.3%) 수준이고, MAE ÷ MRE가 Exponential 0.84, BiMix 4.86(손실 범위 0.72–4.33 밖)이라 두 MAE 값이 바뀐 것으로 보입니다.
- 그림 2–4는 오차 막대와 시드 수가 없고 2위 대비 0.0011, 0.0010, 0.0113 nats(그림 2), 0.0019 nats(그림 4)입니다. 외삽 거리는 N 3.5–8.2배, D 2–3배입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준), 저자 코드·자료 |
| `analysis/03_analysis.md` | 식·증명 검산, 표 2 재계산, 그림 1–5 산술 |
| `analysis/04_code_verification.md` | 코드 대조 D1–D15와 주장 검증 C1–C14 |
| `analysis/mixing_explained_checks.py`, `..._results.json` | 검산 스크립트와 결과 |
| `analysis/refit_eq1_eq3.py`, `refit_cv.py`와 결과 | 식 1·3 재적합과 교차 검증 |
| `analysis/loo_cv.py`, `multistart_tied.py`, `slimpajama7_extrap.py`와 결과 | 62개 leave-one-out 교차 검증(이론 모수 묶음 포함), 7도메인 SlimPajama 규모 외삽 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone --depth 1 https://github.com/meiqwq/Explaining-Data-Mixing-Scaling-Laws repo   # 저자 자료(CSV)용, 커밋 c2bf110
python3 analysis/mixing_explained_checks.py && python3 analysis/refit_eq1_eq3.py && python3 analysis/refit_cv.py
for a in 0 8 16 24 32 40 48 56; do python3 analysis/loo_cv.py $a $((a+8)); done; python3 analysis/loo_cv.py merge
for a in 0 5 10 15 20 25 30 35 40 45 50 55 60; do python3 analysis/multistart_tied.py $a $((a+5)); done; python3 analysis/multistart_tied.py merge
for i in 0 1 2; do python3 analysis/slimpajama7_extrap.py $i; done; python3 analysis/slimpajama7_extrap.py merge
python3 analysis/plot_figs.py
```

검산은 CPU에서 수 초(교차 검증은 약 50초)이고 메모리는 약 470 MB 이하입니다(numpy, scipy, pandas, matplotlib 필요). 표 2의 기준선 재적합, 그림 2–5의 학습, 합성 실험은 하지 않았습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 저자 코드와 자료는 저장소에 라이선스가 없어 이 노트에 포함하지 않고 재계산에만 썼습니다. 이 노트의 스크립트와 결과 파일은 직접 작성한 것입니다.
