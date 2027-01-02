# DETR (arXiv:2005.12872) 분석 노트

Carion et al.(ECCV 2020)의 DETR를 구현 모드로 분석한 노트입니다. 헝가리안 매칭 집합 손실(분류 −확률, L1, GIoU 비용), no-object 가중치, 보조 디코딩 손실, 인코더-디코더 Transformer를 무작위 초기화한 작은 PyTorch 모듈로 짜서(CPU, 학습 없음, pytest 26개) 성질을 확인하고, 표 1·2의 파라미터와 GFLOPs를 닫힌 식으로 다시 계산했습니다. 논문 원문 PDF와 사진이 든 그림은 넣지 않았고(그림 4, 10, 12의 도식·차트만 CC0 1.0 근거로 포함), 공식 코드(`facebookresearch/detr`, Apache-2.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 매칭과 손실은 정답·질의 순열에 불변이고(총 손실 1e-5 일치), scipy 해가 전수 열거와 1e-12 안에서 같습니다. 정답이 질의보다 많으면 min(N, M)쌍만 매칭되고 나머지 정답은 오류 없이 손실에서 빠집니다.
- 공식 코드의 분류 손실은 객체 수가 아니라 가중치 합으로 나눕니다. N = 100, M = 7이면 논문 부록 A.2 서술(객체 수 정규화)보다 2.33배 작고, 정답이 0개면 eos_coef가 약분되어 손실에서 사라집니다.
- 초기화 상태의 매칭 비용 분산은 박스 성분(L1 79%, GIoU 21%)이 거의 전부이고 분류 성분은 0.01%입니다(한 배치).
- 논문의 41.3M은 학습 가능한 파라미터 수(conv1과 layer1을 뺀 41,302,368개)이고 표 2의 네 행도 반올림까지 일치합니다. 본문 §4.2의 "Transformer에 10.8M 남음"은 5.2M이어야 합니다.
- 표 1·2의 GFLOPS는 곱셈-덧셈 기준이고 영상 크기 모수 하나(817×1089)로 7개 행이 1.6% 안에서 재현됩니다. 이 크기의 면적은 COCO val2017 id순 처음 100장의 평균 면적과 0.14% 안에서 같지만, 그 100장의 FLOPs 평균은 논문의 0.98–0.99배이고 100장 선택에 따른 변동이 ±1–2%입니다. 같은 모델의 FPS가 표 1(28)과 표 2(23)에서 다릅니다.
- 이후 문헌(초록 수준): NMS 불필요는 일대일 매칭의 희소 신호 문제로 수정(DETA, H-DETR, Co-DETR), 느린 수렴의 원인 진단은 갈림(TSP, Conditional DETR, DN-DETR), 작은 물체 약점은 다중 스케일 희소 어텐션으로 해소 주장(Deformable DETR, DINO).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·재계산, 이후 문헌 C1-C12와 공식 코드 정적 대조 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 26개 |
| `analysis/arith_checks.py`, `arith_results.json` | 표 1·2의 파라미터와 GFLOPs 재계산 |
| `analysis/coco_size_check.py`, `coco_size_results.json` | COCO val2017 주석의 영상 크기로 평가 변환 후 크기와 FLOPs 평균 계산(주석 파일은 넣지 않음) |
| `analysis/loss_diagnostics.py`, `loss_diagnostics_results.json` | 매칭 비용 성분 크기, 분류 정규화 배율 |
| `analysis/verify_tables.py`, `verify_results.json` | 본문 서술과 표 2-5 재계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장, 논문 도식·차트 세 장 |

## 재실행

```bash
pip install torch scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 arith_checks.py
python3 coco_size_check.py  # COCO val2017 instances 주석(CC BY 4.0)을 ../data/coco/annotations/에 받아 둔 뒤
python3 loss_diagnostics.py
python3 verify_tables.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2005.12872v3, CC0 1.0. 그림 4, 10, 12는 논문에서 잘라 왔고 나머지 그래프는 우리가 그렸습니다.
- COCO val2017 주석은 CC BY 4.0이며 영상 크기만 읽었고 원자료는 넣지 않았습니다(파생 통계만).
- 공식 코드는 Apache-2.0이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다.
