# Interpretability in the Wild: IOI 회로 (arXiv:2211.00593) 분석 노트

Wang, Variengien, Conmy, Shlegeris, Steinhardt, *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small* (ICLR 2023 포스터)를 구현 모드로 분석한 노트입니다. 경로 패칭(부록 B 알고리즘 1)과 회로 평가 세 기준(충실도, 완전성, 최소성)을 유도해 검산하고, 고정 시드 2층 3헤드 attention-only 트랜스포머(PyTorch, CPU, 학습·사전학습 가중치 없음)에서 구현해 pytest 76개로 결정적 성질을 확인했습니다. 논문 원문 PDF와 논문 그림, 저자 코드는 넣지 않았습니다 (원문은 arXiv:2211.00593, 저자 코드는 github.com/redwoodresearch/Easy-Transformer).

## 검증 결과 (요약)

- 간선 단위 경로 패칭은 모든 간선을 합치면 전체 활성 패칭과 같습니다(1e-11). 알고리즘 1을 줄 그대로 옮긴 판은 받는 쪽이 한 종류일 때만 같고, 최종 잔차와 q/k/v를 섞으면 q/k/v를 거친 길이 끊깁니다.
- 주의 패턴을 고정하면 경로 효과가 정확히 더해지고 닫힌 식과 일치합니다. 고정하지 않으면 토이에서 개별 간선 효과의 합이 총 효과와 0.06–0.93 logit 어긋납니다.
- 충실도 틈은 불완전성 점수의 K = ∅ 사례입니다. 토이에 충실도 틈 0.08%, 불완전성 17.7%인 회로가 있습니다.
- 최소성 표(그림 20)의 최솟값은 1.12%이고 두 행의 반올림 구간이 1%를 가로지릅니다. 공개 결과 파일의 탐욕 K 불완전성 최댓값은 3.47로 본문의 3.09와 다릅니다.
- 백업 헤드의 dropout 가설과 Negative Name Mover의 기능은 후속 연구가 수정·일반화했습니다(제목·초록 수준 확인).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(절·부록 번호), 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 이 저장소의 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 경로 패칭 정의 검산, 세 기준 항등식, 인쇄 수치 재계산, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 공식 코드 대조 D1–D4 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 76개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄 수치와 토이 재계산 (공개 결과 파일 부분은 공식 저장소 `repo/pts`가 있을 때만 실행) |

## 재실행

```bash
pip install torch pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 76 passed
python3 recompute.py                           # recompute_results.json
```

## 출처와 라이선스

- 논문: arXiv 2211.00593, CC BY 4.0(arXiv abs 페이지 확인). 이번 게시본에는 논문 그림을 넣지 않았습니다.
- 학회: ICLR 2023 포스터(iclr.cc/virtual/2023/poster/11341).
