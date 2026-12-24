# Refusal in Language Models Is Mediated by a Single Direction (arXiv:2406.11717) 분석 노트

Arditi 외, *Refusal in Language Models Is Mediated by a Single Direction* (NeurIPS 2024 포스터)를 구현 모드로 분석한 노트입니다. 평균 차이 방향(식 2), 방향 제거(식 4), 활성 더하기(식 3), 가중치 직교화(식 5)와 부록 E의 동치를 유도해 검산하고, 무작위 초기화한 작은 디코더(PyTorch float64, CPU, 학습·사전학습 가중치 없음)로 구현해 pytest 61개로 결정적 성질을 확인했습니다. 인쇄 수치(표 2, 3, 5, 8, 10)는 재계산했고 공식 코드는 정적으로만 읽었습니다. 논문 원문 PDF, 논문 그림, 공식 코드, 유해 지시 예시는 넣지 않았습니다 (원문은 arXiv:2406.11717, 코드는 github.com/andyrdt/refusal_direction).

## 검증 결과 (요약)

- 방향 제거와 가중치 직교화는 귀납으로 같고 24개 구성에서 로짓 차이가 1e-10 안입니다. 쓰는 행렬을 하나만 빼도 깨집니다.
- 임베딩을 묶고 최종 정규화 이득이 균일하지 않거나 평균 중심화 LayerNorm이면 정확하지 않습니다(토이에서 이득 표준편차 0.2에 제거 효과의 6%, 0.4에 18%). bfloat16에서는 문자 그대로 같지 않습니다(토이 2.8%).
- 표 8: TruthfulQA만 13개 모델 모두 하락(평균 −3.17%p, p = 0.0002). TinyHellaSwag는 분할 크기가 100문항으로 논문의 400과 다릅니다.
- 공개 결과 파일은 표 5·표 10을 그대로 재현하지 않습니다. §3의 개입에는 무작위 방향 대조가 없고 "하나의 방향"은 충분성의 증거입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표·그림 번호), 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 표 재계산, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C14, 공식 코드 대조 D1–D8 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 61개 (약 0.7초) |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄 수치 재계산과 토이 결과 (공식 코드를 clone해 두면 저장소 결과 대조도 실행) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 61 passed
python3 recompute.py                           # recompute_results.json
python3 plot_figures.py                        # ../figures/own_tied_embedding_and_benchmarks.png
```

## 출처와 라이선스

- 논문: arXiv 2406.11717, arXiv 비독점 배포 라이선스(CC 아님). 이번 게시본의 그래프는 모두 우리가 그렸습니다.
- 학회: NeurIPS 2024 포스터(공식 목록과 proceedings.neurips.cc에서 제목 확인).
