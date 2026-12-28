# Mask2Former (arXiv:2112.01527) 분석 노트

Cheng et al.(CVPR 2022)의 Mask2Former를 구현 모드로 분석한 노트입니다. masked attention, 다중 해상도 라운드 로빈 디코더, 점 공유 헝가리안 매칭 비용, 점 샘플링을 무작위 초기화한 작은 PyTorch 모듈로 짜서(CPU, 학습 없음, pytest 22개) 성질을 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드(`facebookresearch/Mask2Former`, MIT)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 가려진 위치의 어텐션 가중치는 모든 헤드에서 정확히 0이고, 출력은 가려진 위치의 K, V에 의존하지 않습니다. 식 2의 -inf 가산 형태와 1e-12 안에서 같습니다.
- 한 질의의 마스크가 전부 비면 논문 식 2-3은 NaN이고, 공식 코드는 그 행의 가림을 풀어 전체 어텐션으로 되돌립니다(논문에 없는 동작). 구현은 코드와 같게 되돌립니다.
- 층 i가 해상도 i mod 3의 특징을 쓰는 라운드 로빈 순서, 학습 가능한 질의의 첫 예측이 영상과 무관함, 질의·정답 순열에 대한 매칭 불변성(전수 열거와 scipy 일치)을 확인했습니다.
- 표 재계산: PQ = (80 PQTh + 53 PQSt)/133 일치. "6배 빠른 수렴"은 에폭 비이고 반복 수로는 1.5배(R50), Swin-L 행은 Mask2Former가 더 많이 돕니다. 표 4d의 FLOPs 네 차이가 디코더 MAC 산술(모수 1개)로 7% 안에서 재현되고, 표본 밖의 표 4a 차이(13G)는 중간 마스크 예측 9번(12.8G)과 맞습니다. 모델 전체(백본, 픽셀 디코더 포함) MAC 산술은 R50 222.9G(논문 226G), R101 289.2G(293G)로 1.5% 안에서 맞고 Swin-L만 7.5% 낮습니다. 점 손실의 12 GB 절감은 단순 텐서 산술로도 CPU 실측(마스크 손실은 마스크당 층당 정답 해상도 텐서 3개분 보관)으로도 설명되지 않았습니다.
- 이후 문헌: 마스크 어텐션은 추론에 필수가 아닐 수 있음(EoMT, arXiv:2503.19108), 한 번에 학습(OneFormer, arXiv:2211.06220), 수치 초과(Mask DINO, arXiv:2206.02777).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·표 재계산, 이후 문헌 C1-C11과 공식 코드 정적 대조 D1-D8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 22개 |
| `analysis/arith_checks.py`, `arith_results.json` | FLOPs 산술 적합, 점 손실 메모리 산술 |
| `analysis/verify_tables.py`, `verify_results.json` | 표 1, 2, 4, XI 재계산, 에폭 대 반복 수 |
| `analysis/flops_full_model.py`, `flops_full_model_results.json` | 모델 전체 MAC 산술(표 1, 2, 4의 FLOPs 열) |
| `analysis/saved_tensor_measure.py`, `saved_tensor_measure_results.json` | 마스크 손실 대 점 손실이 보관하는 텐서의 CPU 실측 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 arith_checks.py
python3 verify_tables.py
python3 flops_full_model.py
python3 saved_tensor_measure.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2112.01527v3, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 MIT이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다.
