# Patch n' Pack: NaViT (arXiv:2307.06304) 분석 노트

Dehghani 외, *Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution* (Google DeepMind, NeurIPS 2023 포스터)를 구현 모드로 분석한 노트입니다. 시퀀스 패킹, 블록 대각 마스크, 예제별 풀링, 분해·분수 위치 임베딩, 토큰 버리기를 식으로 다시 쓰고 무작위 초기화한 작은 ViT(PyTorch, CPU, 학습·사전학습 가중치 없음)의 순전파로 구현해 pytest 83개로 결정적 성질을 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). 저자 공식 코드는 공개되지 않았습니다(원문은 arXiv:2307.06304).

## 검증 결과 (요약)

- 묶은 순전파는 이미지별 개별 순전파와 1e-10 안에서 같습니다(5개 설정 × 3개 묶음). 마스크를 빼면 1e-3 넘게 어긋나고, 다른 예제·패딩 토큰으로의 입력 기울기는 정확히 0입니다.
- 패킹의 추가 어텐션 비용은 닫힌 식 n(k-1)/(6d+n)이고 논문의 그림 4와 일치합니다. 밀집 마스크 구현의 값이며 블록 안에서만 계산하는 varlen 커널에서는 0입니다.
- 표 2의 "TPU 시간" 열은 시간 단위일 수 없는 크기이고 FLOPs에 비례하지 않습니다. 계산량을 층 FLOPs로 맞추면 "5배 많은 이미지"는 3.7-4.2배입니다. 시퀀스당 이미지 수는 토큰 버리기 없이는 설명되지 않으며(역산한 평균 버리기 비율 B/16 약 53%) 비율이 적혀 있지 않습니다.
- 부록 A.4의 Beta 모수는 그림 14(a)의 인쇄 값 12개를 ±0.6%p 안에서 재현합니다. 부록 A.5 일정 식의 µ, τ는 부록에 없습니다.
- 후속 연구는 패킹 구조를 그대로 쓰지만 위치 표현은 보간한 학습 2D 절대 임베딩이나 2D RoPE로 갈라졌습니다(제목·본문 일부 절 수준 확인).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(절·식 번호), 실험 주장 표, 한계 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 후속 연구, 자료 표 |
| `analysis/03_analysis.md` | 마스크 항등식, 위치 임베딩, 패킹 비용 닫힌 식, 토큰 버리기, 표 재계산, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C11, 공개 구현 대조 D1-D5 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 83개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄 수치 재계산과 패킹 효율 산술 (그림 14 재계산에 scipy 필요) |

## 재실행

```bash
pip install torch scipy pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 83 passed
python3 recompute.py                           # recompute_results.json
```

## 출처와 라이선스

- 논문: arXiv 2307.06304, arXiv 비독점 배포 라이선스(abs 페이지 확인, CC BY 아님). 논문 그림은 넣지 않았습니다.
- 학회: NeurIPS 2023 포스터(neurips.cc/virtual/2023/poster/71435).
