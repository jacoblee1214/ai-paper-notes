# Perception Encoder (arXiv:2504.13181, NeurIPS 2025 구두) 분석 노트

Bolya 외(Meta FAIR)의 주장 "대조 학습 비전 인코더의 가장 좋은 특징은 마지막 층이 아니라 중간 층에 있고, 정렬 튜닝(PElang, PEspatial)으로 이를 끌어올릴 수 있다"를 논문 v2에 인쇄된 표·그림 값과 공식 코드(`https://github.com/facebookresearch/perception_models`)로 다시 확인했습니다. 모델 추론, 학습, 시뮬레이션, API 호출, 설치는 하지 않았고 체크포인트와 데이터는 받지 않았습니다. 논문은 `https://arxiv.org/abs/2504.13181`에서 받을 수 있습니다.

## 요약

- 마지막 층이 나쁘다는 결론은 큰 효과로 지지됩니다(PEcore G의 DAVIS 최적 56.8 대 마지막 42.8). 효과 크기는 모델마다 다릅니다(AIMv2 25.4, SigLIP2-so 6.1, CLIP-L 2.3, DINOv2-g 0.0).
- 층 선택은 모두 평가 집합에서 이뤄졌고(그림 8, 표 9, 표 10 기준선, 표 13, NYU 에폭) 시드·구간이 없습니다. 1점 안팎의 차이는 판단할 수 없습니다.
- "AIMv2·DINOv2에 필적한다"는 과제 선택에 의존합니다(시각 Q&A −2.2, grounding −1.9, 추적 −1.7, 검출 +0.3 AP, 그림 8에 없는 ADE20k는 DINOv2-g보다 7.2점 낮음).
- 정렬은 끌어올림 이상입니다(PEspatial G의 ADE20k 49.3은 PEcore 최적 41.5를 넘고, PElang의 OCR 우위는 문서 정렬 데이터와 겹침). 표 10의 PElang 우위는 OCR·차트·문서에 집중됩니다.
- 공개 코드에는 층 스윕과 공간 정렬 학습 코드가 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D8, 주장 검증 C1-C11 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 3장 |

## 재실행

```bash
# matplotlib 필요(재계산은 표준 라이브러리만)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 이내, 인쇄값만 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 세 장을 씀
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 표 10의 문항 수는 논문에 없어 공개 표준 분할 크기를 가정했습니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았습니다. 모든 그림과 결과 JSON은 인쇄값에서 우리가 계산·작성한 것입니다. 공식 코드와 원문 PDF는 넣지 않았습니다.
