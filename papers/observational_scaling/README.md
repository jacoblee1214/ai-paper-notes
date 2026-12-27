# Observational Scaling Laws and the Predictability of Language Model Performance (arXiv:2405.10938) 분석 노트

Ruan, Maddison, Hashimoto(NeurIPS 2024 스포트라이트)를 검증 모드로 분석한 노트입니다. 저자가 공개한 점수 표(`eval_results/*.csv`, 약 270 KB)를 받아 PCA, 결측 보정, 시그모이드 적합, 사전 등록 분할을 numpy로 다시 짜서 재계산했습니다. **저자 코드는 실행하지 않았고** 학습, 추론, 표본 추출, 모델 평가는 없습니다. 논문은 CC BY 4.0이라 차트인 그림 2, 5, 6을 출처와 함께 넣었고(그림 1은 제3자 로고가 있어 제외) 나머지 그림은 직접 그렸습니다. 원문 PDF와 저자 데이터는 넣지 않았습니다.

## 검증 결과 (요약)

- 그림 2(상위 3 PC 0.967, PC1 0.80)와 가중치, 그림 4의 FLOPs 기준 MSE 4개와 관측 기준 3개, 그림 5와 C.5의 MSE, 표 C.1의 벤치마크 가중치가 소수 둘째 자리까지 다시 나옵니다. 그림 4의 MSE_test는 시험 모델과 사전 등록 모델의 합입니다.
- Persian QA의 PC3 계수는 식별되지 않습니다(학습 SSE가 1% 안일 때 시험 MSE 2.9e-3에서 1.3e-2). 논문 3.2e-3 대신 5.8e-3이 나옵니다.
- PC 3개일 때만 FLOPs보다 낮습니다. 산술에서 PC 1-2개는 FLOPs보다 나쁩니다. 입력이 점수라 기준선과 정보가 다릅니다.
- 에이전트 예측은 시험 모델 1-2개이고, 학습 집합에 GPT-3.5와 Claude-1.3이 있으며, 시험 20-30%에서 MSE가 6-140배 커집니다.
- 2024-10 이후 공개 모델(Qwen2.5, DeepSeek-V3, Gemma 3) 12개의 점수를 기술 보고서 표에서 모았지만 8개 벤치마크와 shot이 모두 같은 모델은 없어 사전 등록 계수의 엄격한 시험은 0개입니다. Gemma 3 3개를 결측 2개 보정으로 조건부 시험하면 'GSM CoT + Greedy' MSE 2.6e-3(사전 등록 모델 8.4e-3)으로 모순되지 않으나 보정 민감도가 오차보다 큽니다. 같은 모델도 출처에 따라 GSM8K가 평균 5.4%p 달랐습니다.
- 그림 6b의 가중치는 K=2로 전체 모델을 적합한 값이고 표 C.1(K=3)과 다릅니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 자료 표, 이후 문헌 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D10, 주장 검증 C1-C13 |
| `analysis/obs_lib.py`, `obs_checks.py`, `obs_checks_results.json` | 재구현, 재계산, 결과 |
| `analysis/obs_new_models.py`, `obs_new_models_results.json` | 2024-10 이후 공개 모델 12개 점수 수집(기술 보고서 표 값), 출처 간 차이, Gemma 3 조건부 시험 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 2, 5, 6과 직접 그린 그래프 |

## 재실행

```bash
git clone --depth 1 https://github.com/ryoungj/ObsScaling /tmp/obs && mkdir -p data && cp /tmp/obs/eval_results/*.csv data/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/obs_checks.py && python3 analysis/obs_new_models.py && python3 analysis/plot_figs.py
```

실행은 CPU 15초 안팎, 메모리 약 150 MB입니다(numpy, scipy, pandas, matplotlib). 저자 저장소(Apache-2.0)의 데이터는 이 노트에 포함하지 않았습니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 저자 코드와 점수 표는 Apache-2.0(github.com/ryoungj/ObsScaling)입니다.
