# FastV (arXiv:2403.06764) 분석 노트

Chen 외, *An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models* (Peking University, Alibaba, ECCV 2024 구두)를 구현 모드로 분석한 노트입니다. 식 (5)의 FLOPs 산술을 검산하고, 무작위 초기화한 작은 디코더(PyTorch, float64, CPU, 학습·사전학습 가중치·데이터셋 없음)에 점수 세 가지(공식 코드의 마지막 토큰 행, 논문 글의 받은 평균 어텐션, 열 합), 지우는 판과 마스크판, 정적 KV 캐시 디코딩을 구현해 pytest 75개로 결정적 성질을 확인했습니다. 논문 표 1-7과 그림 3의 인쇄 수치를 재계산했고, 공식 코드는 정적으로만 읽었습니다(실행 안 함). 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(원문은 arXiv:2403.06764).

## 검증 결과 (요약)

- 표 1의 "Flops(B)" 열은 총 FLOPs가 아니라 층 하나 평균입니다(LLaVA-1.5-7B, n=611에서 99.16B 대 인쇄 99.3B). 13B 10행은 0.7% 안, 7B는 12행 중 11행이 1.4% 안에서 재현됩니다.
- 초록의 "45% 감소"는 이미지와 시스템 프롬프트만 있는 입력의 값이고, 지시문 135토큰이면 37.0%입니다. 열이 층 평균이라 40층 13B와 32층 7B를 총 FLOPs로 비교하면 K=2, R=50%에서 13B+FastV는 7B의 1.065배입니다.
- 논문 글(받은 평균 어텐션)과 공식 코드(마지막 토큰 행)의 선택 기준이 다르고, 균등 어텐션이면 "받은 어텐션" 점수는 닫힌 식 H_n - H_j로 앞 토큰이 높습니다.
- 지우는 판과 마스크판은 남은 토큰 위치 번호를 유지하면 같은 출력을 냅니다. 정적 KV 캐시 디코딩은 같은 열 마스크의 전체 재계산과 같습니다.
- K=2, R=50%의 성능 차이는 표본 오차 안이고(구분되지 않음), 무작위 순위와의 평균 격차는 0.73입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 관찰, 방법(식 번호), 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 후속 연구, 자료 표 |
| `analysis/03_analysis.md` | 식 (5) 검산, 선택 규칙, 결정적 성질, KV 산술, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 공식 코드 대조 D1-D8 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 75개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (scipy 필요) |
| `analysis/plot_eq5.py`, `figures/eq5_flops_reduction.png` | 식 (5) 감소율 차트 (우리가 그림) |

## 재실행

```bash
pip install torch scipy pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 75 passed
python3 recompute.py                           # recompute_results.json
python3 plot_eq5.py                            # ../figures/eq5_flops_reduction.png
```

## 출처와 라이선스

- 논문: arXiv 2403.06764, CC BY 4.0(abs 페이지 확인). 이 노트에는 논문 그림을 넣지 않았고 차트는 직접 그렸습니다.
- 학회: ECCV 2024(ecva.net 논문 목록에서 제목·저자 확인, DOI 10.1007/978-3-031-73004-7_2).
- 공식 코드 pkunlp-icler/FastV는 라이선스가 명시되어 있지 않아 이 노트에 포함하지 않았습니다.
