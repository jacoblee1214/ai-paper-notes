# Masked Autoencoders Are Scalable Vision Learners (MAE, arXiv:2111.06377) 분석 노트

He 외(CVPR 2022)의 MAE를 구현 모드로 분석한 노트입니다. 이미지마다 다른 순열로 75%를 가리는 마스킹, 보이는 패치만 받는 인코더, 마스크 토큰을 다시 넣는 디코더, 가린 패치에서만 계산하는 픽셀 손실(정규화 목표 포함)을 작은 ViT로 직접 구현하고(CPU, 학습 없음, pytest 33개), 순전파 성질과 원문 ViT-B/L/H 설정의 연산량·파라미터 수를 닫힌 식으로 검산했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(그래프는 모두 우리가 그렸습니다). 공식 코드(facebookresearch/mae)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 인코더 출력과 디코더 예측은 가린 패치의 픽셀에 의존하지 않고(최대 절대차 0), 손실의 예측 기울기는 보이는 패치에서 정확히 0입니다. 정규화 픽셀 목표는 패치의 아핀 변환에 불변입니다.
- 인코더에 마스크 토큰을 넣을 때 대비 순전파 연산량 비율(75%): ViT-L 8x512 디코더 3.23배(논문 표 1c 3.3배), 인코더 단독 4.03배. 디코더까지 합친 비율은 모든 설정에서 4 아래(최대 3.97). ViT-B에서는 같은 디코더가 순전파의 55%.
- 파라미터 수: 분류용 ViT-B/L/H 86.4M, 304.1M, 631.7M (논문 표 12: 86M, 304M, 632M).
- 표 1의 0.1-0.3%p 차이는 ImageNet 검증 표본 오차(50,000장)와 공식 README의 미세조정 시드 분산 안이라 구별되지 않습니다.
- 공식 코드의 `int(L * (1 - r))`는 L = 100, 400에서 비율 55%, 80%, 90%가 한 패치 어긋납니다.
- 사전학습, 미세조정, 선형 탐침 정확도와 마스킹 비율 곡선의 정확도는 학습이 필요해 재현하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C10과 공식 코드 정적 대조 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 33개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
python3 -m pytest analysis -q            # 33개, 약 1초
cd analysis
python3 run_checks.py                    # results.json (수 초)
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2111.06377v3, CC BY 4.0. 그래프는 모두 우리가 그렸습니다.
- 이 폴더의 구현은 논문과 공식 코드의 절차를 보고 직접 짠 것이고 공식 코드를 복사하지 않았습니다(공식 코드는 CC BY-NC 4.0).
