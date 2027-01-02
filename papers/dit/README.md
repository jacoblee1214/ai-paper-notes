# DiT (arXiv:2212.09748) 분석 노트

Peebles와 Xie의 *Scalable Diffusion Models with Transformers*(ICCV 2023)를 구현 모드로 분석한 노트입니다. 무작위로 초기화한 작은 DiT(차원 256 이하, 토큰 64개 이하)의 순전파와 초기화 시점 기울기 한 번, 닫힌 식 산술로 adaLN-Zero의 항등성, 조건 주입 방식별 차이, 패치 크기별 토큰 수, 표 4의 Gflops와 파라미터를 검산했습니다(PyTorch CPU float64, pytest 46개). 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행, FID 재현은 하지 않았습니다. 논문 원문 PDF와 공식 코드는 넣지 않았고(원문은 arXiv:2212.09748, 공식 코드는 github.com/facebookresearch/DiT, CC BY-NC 4.0), 논문 그림은 도식인 그림 3 하나만 넣었습니다.

## 결과 요약

- 표 1, 4의 Gflops와 파라미터는 닫힌 식으로 재현됩니다(Gflops 0.6% 이내, 파라미터는 반올림 일치). "Gflops"는 곱셈-덧셈 한 쌍을 1로 센 값(GMACs)입니다.
- adaLN-Zero 블록은 초기화에서 비트 단위 항등이고, 첫 역전파의 기울기는 최종 선형에만 갑니다. adaLN 대 adaLN-Zero 비교에는 초기화 외에 게이트 유무(블록당 2d² 파라미터)가 섞여 있습니다.
- 그림 8의 상관 -0.93은 표 4의 12점에서 log10 Gflops 기준으로 -0.930(95% 구간 -0.98에서 -0.76)입니다. 선형 Gflops로는 -0.73이고, 같은 Gflops 대역(5-7.4)에서 FID가 68에서 119까지 갈립니다.
- 패치를 반으로 줄일 때 Gflops는 8에서 4로 갈 때 3.93배("적어도 4배"가 아님). cross-attention 부담은 16.0%, XL/2는 LDM-4보다 14.5% 더 많은 Gflops를 씁니다.
- FID 2.27 대 StyleGAN-XL 2.30의 격차(1.3%)는 복호기 선택(2.27-2.46)과 FP32 재평가(2.21, 공식 README)보다 작습니다.
- 후속 계산: adaLN-Zero는 깊이 4-24, 폭 64-256의 초기화에서 순전파·역전파 크기 비가 정확히 1이고, 게이트 없이 변조만 0으로 둔 adaLN은 깊이 24에서 4.6-5.9배로 커집니다(항등성은 게이트에서 나옴). SiT, SiT+REPA, EDM2 표에서 log Gflops-FID 상관은 -0.93에서 -1.00이지만 단조 크기 축이라 약한 검증이고, 같은 Gflops에서 레시피만 바꾸면 FID가 0.41-0.88배, 로그-로그 기울기는 -0.19에서 -0.69입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1-C16과 코드 대조 D1-D12 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py`, `test_followup.py` | 구현과 pytest 50개 |
| `analysis/r1_init_scaling.py`, `r2_cross_recipe.py`와 결과 json | 후속: 깊이·폭별 초기화 시점 크기, 다른 레시피 표의 Gflops-FID 상관 |
| `analysis/run_checks.py`, `run_checks_results.json` | 표 4 재계산, 상관, 활성 크기 검산과 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장과 논문 그림 3(CC BY 4.0) |

## 재실행

```bash
pip install torch matplotlib pytest numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2212.09748v2, CC BY 4.0. `figures/paper_fig3_architecture.png`는 논문 그림 3(도식)을 잘라 옮긴 것이고 나머지 그래프는 우리가 계산해 그렸습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
- 공식 코드(facebookresearch/DiT)는 CC BY-NC 4.0이며 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 식으로 직접 짰습니다.
