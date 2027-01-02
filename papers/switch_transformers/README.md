# Switch Transformers (arXiv:2101.03961) 분석 노트

Fedus, Zoph, Shazeer(JMLR 2022)의 Switch Transformers를 구현 모드로 분석한 노트입니다. top-1 라우터, 용량 계수와 토큰 버림, 보조 부하 균형 손실과 그 기울기의 닫힌 식, 라우터 정밀도 세 방식을 PyTorch로 짜서(CPU, pytest 41개) 무작위 초기화한 작은 MoE 층에서 **학습 없이** 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드(Mesh TensorFlow, flaxformer, 모두 Apache-2.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 손실의 로짓 기울기는 (αN/T)·p_k·(f_k − Σf_ip_i)이고 autograd와 1e-14 안에서 일치하며, f가 균등이면 기울기가 정확히 0입니다.
- "균등에서 최소 1"은 P = f인 보정된 라우터에서만 하한입니다. argmax와 모순 없는 (f, P) 중에는 N = 2에서 7/8, N = 64에서 0.064까지 내려가는 점이 있습니다.
- 균형이 완벽한 무작위 배정에서도 전문가당 평균 토큰 8개 그룹은 cf 1.25에서 5.2%를 버립니다(정확한 이항 합). 버림은 전문가 수가 아니라 그룹당 전문가당 토큰 수에 달렸습니다.
- 파라미터 수를 닫힌 식으로 다시 세면 T5-Base, Switch-Base, Switch-C가 표와 맞지만, 표 9의 Switch-XXL은 64 전문가가 아니라 128 전문가일 때만 395B입니다. "Switch-XXL이 Switch-C의 약 10배 FLOPs"는 표 9로 7.1배입니다.
- 부록 F 의사코드는 실코드와 세 곳 다릅니다(전문가당 C−1개만 남는 1 기반 순번, 로짓에 더하는 jitter, 행렬곱 뒤에 올리는 float32).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 검산과 표 재계산, 주장 C1-C10과 불일치 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 41개 |
| `analysis/run_experiments.py`, `results.json` | 산술, 정확한 기대 버림, 손실 범위, 정밀도, 표 재계산 |
| `analysis/plot_figures.py`, `figures/` | 직접 그린 그래프 세 장 |

## 재실행

```bash
pip install torch scipy matplotlib pytest
python -m pytest analysis/test_minimal_impl.py -q
cd analysis
python run_experiments.py
python plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2101.03961v3, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 직접 계산해 그렸습니다.
- 공식 코드는 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명과 코드 읽기로 직접 짰습니다.
