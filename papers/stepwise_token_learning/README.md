# Smooth Scaling Laws Hide Stepwise Token Learning (arXiv:2606.29858) 분석 노트

Wang 외(Xiaohongshu, NeurIPS 2026 스포트라이트)를 검증 모드로 분석한 노트입니다. 손실의 거듭제곱 법칙이 토큰별 시그모이드 전이(학습 시간)의 분포로 정해진다는 주장을, 저자가 공개한 토큰 1만 개 미리보기(스텝 54점, 데이터 50점, 모델 60점)와 합성 Mano 1만 토큰을 논문 식 1로 직접 구현한 적합기에 넣어 점검했습니다. 공식 코드는 정적으로만 읽었고 실행하지 않았습니다. **모델 학습, 추론, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이고 PDF에 회사 저작권 고지가 없어 도식·차트인 그림 1, 3, 4, 5, 6을 출처와 함께 넣었습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2606.29858).

## 검증 결과 (요약)

- 평균 손실의 거듭제곱 적합은 E가 논문과 0.01–0.09 차이로 맞지만, 스텝 축은 0.68자릿수 창이라 α가 0.53–0.83에서 구분되지 않습니다.
- 토큰별 시그모이드 중앙 R²는 0.10–0.16이고 R²>0.8은 0.06–1.6%입니다.
- 학습 시간 스펙트럼의 43–59%가 관측 창의 첫 칸에 몰리고, 첫 칸을 빼면 스텝 축의 기울기가 −2.70에서 −0.59가 됩니다. 이 칸들에서 거듭제곱과 로그정규는 구분되지 않습니다.
- 단계 없는 지수·쌍곡 감소 60개도 같은 적합기에서 R² 0.993 이상입니다.
- 재구성은 6점 블록에서 체크포인트 잡음 천장 수준으로 맞지만 델타 펄스도 비슷해 검증력이 낮습니다.
- 합성 Mano에서는 계단이 실재합니다. 11% 가속은 실행 1개입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 자료 표 |
| `analysis/03_analysis.md` | 평균 곡선 적합, 지수 대응, 재구성, 토큰 적합 품질, 반례, 합성 Mano, 개입 실험 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 불일치 D1–D5, 코드 확인 |
| `analysis/tokfit.py`, `fit_axes.py`, `stepwise_checks.py`, `stepwise_checks_results.json` | 직접 구현한 시그모이드 적합기, 적합 캐시 생성, 검산 전부와 결과 |
| `analysis/stepwise_r_checks.py`, `stepwise_r_results.json` | R1(τ 제약 해제), R2(지수·쌍곡·시그모이드 AICc), R3(τ 삼분위별 정렬 평균) |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/crop_figures.py`, `report/figures/` | 논문 그림 잘라내기(CC BY 4.0)와 그림 |

## 재실행

```bash
mkdir -p paper data/previews data/examples/synthetic_mano_uniform_validation_10k
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2606.29858v3
B=https://huggingface.co/datasets/applewpj/token-learning-spectrum-examples/resolve/main
for f in axes step_axis_1m d_axis_1m m_axis_1m synthetic_mano_uniform_validation_10k; do curl -L -o data/previews/$f.parquet $B/previews/$f.parquet; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for n in step_axis_1m d_axis_1m m_axis_1m synthetic_mano_uniform_validation_10k; do python3 analysis/fit_axes.py $n 8000; done
python3 analysis/stepwise_checks.py && python3 analysis/make_figures.py
```

적합은 CPU에서 축마다 수 십 초이고 메모리는 최대 약 0.6 GB입니다(numpy, scipy, pandas, pyarrow, torch, matplotlib 필요). 100만 토큰 행렬(축마다 180–220 MB)은 받지 않았고 미리보기(축마다 약 2.5 MB)만 썼습니다. `report/crop_figures.py`만 원문 PDF가 있어야 돕니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 논문 그림(paper_fig*)은 원문에서 잘라낸 것이고 출처는 Wang 외, arXiv:2606.29858(CC BY 4.0)입니다. 저자 코드와 데이터는 MIT 라이선스이며 이 노트에는 들어 있지 않고 위 주소에서 받습니다. 이 노트의 문장과 직접 그린 그래프, 스크립트는 분석 결과입니다.
