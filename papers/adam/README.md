# Adam (arXiv:1412.6980) 분석 노트

Kingma & Ba(ICLR 2015)의 Adam과 AdaMax를 구현 모드로 분석한 노트입니다. 알고리즘 1·2를 PyTorch로 짜서(CPU, 학습 없음, pytest 41개) 논문의 식과 성질을 무작위 텐서와 스칼라 기울기 수열로 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아닌 비독점 배포 라이선스라서). 공식 코드 저장소는 없고, 비교 대상은 `torch.optim.Adam`, `Adamax`의 호출(최대 10스텝)입니다.

## 결과 요약

- `torch.optim.Adam`과 10스텝 최대 절대차 1.1e-16. 편향 보정은 3점 분포 전수 열거(t <= 7)에서 유리수로 정확히 불편(E[v_t] = E[g^2](1 - beta2^t)).
- 2.1절의 스텝 크기 상한은 "0이다가 한 번 튀는 수열"에서만 맞습니다. 모든 수열의 정확한 상한은 sqrt(sum a_i^2 / b_i)이고 기본값(0.9, 0.999)에서 극한 7.27 alpha(논문 3.16), (0.9, 0.99)에서 2.35 alpha(논문 "< alpha")입니다.
- 정리 4.1은 Reddi 외(arXiv:1904.09237)의 1차원 반례를 산술로 돌려 확인: C=3, beta1=0, beta2=1/(1+C^2)에서 Adam은 x=+1에 고정되고 평균 regret 0.681(하한 0.667), AMSGrad는 0.024. beta2를 키우거나 beta1=0.9로 두면 실패하지 않습니다.
- AdaMax는 p -> infinity 극한이 맞고(p=2048에서 상대 오차 6.7e-5), |Delta| <= alpha는 기본값에서 1.009 alpha까지 갑니다. `torch.optim.Adamax`는 기본 eps가 |g|에 더해져 알고리즘 2와 다릅니다.
- 논문의 학습 곡선(MNIST, IMDB, CIFAR-10, VAE)은 재현하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C10과 PyTorch 정적 대조 D1-D5 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 41개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch sympy numpy matplotlib pytest
python3 -m pytest analysis -q
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 1412.6980v9, arXiv 비독점 배포 라이선스. 그래프는 모두 우리가 그렸습니다.
- 이 폴더의 구현은 논문의 식으로 직접 짰습니다.
