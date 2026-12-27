# I-JEPA (arXiv:2301.08243) 분석 노트

Assran et al.의 Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture(CVPR 2023)를 구현 모드로 분석한 노트입니다. 멀티블록 마스킹, 문맥·타깃 인코더, 좁은 예측기, EMA 타깃, 잠재 공간 손실을 **무작위 초기화한 작은 ViT와 고정 시드 텐서**로 확인했습니다(PyTorch, CPU, float64, pytest 35개). 학습은 하지 않았고 공식 코드는 정적으로 읽은 뒤 논리를 다시 짰고, 마스크 collator만 실행해 재구현과 대조했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다.

## 결과 요약

- 공개 설정(16x16 격자)에서 문맥 블록은 크기(15x15)와 위치(왼쪽 위)가 모두 고정이고, 마지막 행·열은 어떤 블록에도 들어가지 않으며, 타깃의 scale과 aspect가 한 난수로 결합돼 모양이 6가지뿐입니다. 표 6의 평균 비율 0.25는 배치 최솟값으로 자른 뒤의 값(배치 128에서 0.28)에 가깝습니다.
- 코드의 손실은 L2가 아니라 층 정규화된 타깃에 대한 smooth-L1이고, 사전학습 입력에 RandomResizedCrop(0.3-1.0)이 있으며, 가중치 감쇠는 코사인, 워밍업은 40 에폭입니다.
- 상수 표현은 손실 0·기울기 0의 고정점입니다. 논문은 붕괴를 측정하지 않고 이후 문헌(초록)은 EMA만으로는 붕괴를 막지 못하거나 붕괴 평형이 안정할 수 있다고 봅니다.
- 한 반복의 MAC는 MAE의 2.34배라 "반복당 7% 느림"과 어긋나고 총 계산량 비 2.28배는 "10배 이상 효율적"을 지지하지 않습니다. 5배 적은 반복과 16 x 72 = 1152 GPU 시간은 산술과 맞습니다.
- 정확도 표는 학습이 필요해 재현하지 않았고 모두 단일 실행입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·마스크 산술·표 산술, 이후 문헌 C1-C9, 코드 대조 D1-D9, 서술 소견 E1-E6 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 35개 |
| `analysis/run_checks.py`, `results.json` | 마스크 통계, MAC·파라미터, 표 산술, EMA 몫 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
cd analysis
python3 run_checks.py       # results.json (수 초)
python3 plot_figures.py     # figures/own_*.png
```

## 출처와 라이선스

- 논문: arXiv 2301.08243v3, arXiv 비독점 배포 라이선스(CC BY 아님). 이 노트의 그래프는 모두 우리가 계산해 그렸습니다.
- 공식 코드 `facebookresearch/ijepa`(CC BY-NC 4.0)는 정적으로 읽고 마스크 collator만 실행했으며 이 폴더에 넣지 않았습니다. 구현은 논문 식과 코드 논리를 읽고 직접 짠 것입니다.
