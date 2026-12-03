# SimCLR (arXiv:2002.05709) 분석 노트

Chen 외(ICML 2020)의 SimCLR를 구현 모드로 분석한 노트입니다. 정규화 온도 교차 엔트로피(NT-Xent), 투영 헤드, 두 뷰 배치, 자르기·색 왜곡·블러 증강을 PyTorch로 구현하고(CPU, 학습 없음, pytest 67개) 식 검산, 표 2의 기울기와 음성 가중, 정렬·균일성 대응, ResNet-50 파라미터·FLOPs 산술, 논문 표의 표본 오차 점검을 했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아닌 비독점 배포 라이선스라서). 공식 코드(google-research/simclr)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 식 (1)은 (2N-1)-클래스 교차 엔트로피와 같습니다(차이 1.8e-15). 모든 유사도가 같으면 손실이 log(2N-1)입니다.
- 표 2의 NT-Xent 기울기는 autograd와 최대 1.1e-13 안에서 일치하고 음성 가중치는 softmax(s/tau)입니다. 무작위 토이(음성 4094개)에서 유효 음성 수는 tau = 1에서 4063, 0.1에서 2006, 0.01에서 3.8입니다.
- 앵커별 손실은 정렬 항 |z_i - z_j|^2/(2 tau)와 t = 1/(2 tau)인 균일성 꼴 로그합 항의 합과 정확히 같습니다.
- L2 정규화가 없으면 노름으로 손실을 0까지 줄일 수 있습니다(배율 10에서 0.0014).
- ResNet-50 파라미터 분석식이 표 6의 24, 94, 375M을 재현합니다(23.5, 93.9, 375.4).
- 공식 코드의 손실은 논문 L의 2배이고 기본 투영 헤드는 3층+BN입니다.
- 부록 B.2의 증강 확대 이득 +0.2, +0.3은 평가 표본 오차(5만 장) 안입니다.
- 선형 평가 정확도, 증강 조합, 투영 헤드 효과는 학습이 필요해 재현하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C11과 공식 코드 정적 대조 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 67개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
python3 -m pytest analysis -q            # 67개, 1초 안팎
cd analysis
python3 run_checks.py                    # results.json (수 초, 메모리 100 MB 미만)
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2002.05709v3, arXiv 비독점 배포 라이선스. 그래프는 모두 우리가 그렸습니다.
- 이 폴더의 구현은 논문의 식과 부록 A로 직접 짰습니다.
