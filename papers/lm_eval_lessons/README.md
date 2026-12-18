# Lessons from the Trenches on Reproducible Evaluation of Language Models (arXiv:2405.14782) 분석 노트

lm-evaluation-harness 개발자 30명의 평가 재현성 권고 논문(v3, 2026-05-31)을 검증했습니다. 실험은 표 1(모델 5개, 프롬프트 형식 2개) 하나라서 표 1과 본문 수치를 다시 계산하고(표 ± 의 정체, 형식 효과의 크기·유의성·순위, 단일 실행 오차, 부록 식 검산), 권고마다 근거 종류(실증, 인용, 일화, 설계)를 가려 주장 검증 C1-C16을 하고, 하니스 코드(논문 실험 판 v0.4.2와 HEAD)를 정적으로 대조했습니다. 하니스 실행, 모델 호출, 설치, 시뮬레이션은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2405.14782`에서 받을 수 있습니다.

## 요약

- ARC-C에서 프롬프트 형식 변경은 -14.3~+24.6%p(20%p 초과는 20칸 중 2칸), 본문 ARC-Easy는 -45.9%p이고 9/10 칸이 Holm p < 0.01입니다. 방향은 모델마다 다릅니다.
- 같은 열에서 순위가 구분되게 뒤집히는 쌍은 없고(NeoX/Falcon 한 쌍, 둘 다 n.s.), 서로 다른 형식의 수치를 섞을 때만 겉보기 뒤집힘이 납니다(40쌍 중 2).
- 표 ± 는 부트스트랩이 아니라 닫힌 식 95% 구간이고, MMLU ± 는 그룹 표준오차가 과목 평균 분산을 빼서 이항 구간보다 좁습니다(추정).
- v3는 v1의 실증 요소(다중 프롬프트 사례, 아키텍처 12개 사용 표)를 삭제했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 구성, 주장, 표 1, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_claim_verification.md` | 주장 검증(C1-C16)과 코드 대조(K1-K4, D1-D4) |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 우리가 그린 그래프 4장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 미만
python3 -I analysis/plot_figures.py
```

`recompute.py` 안의 표 1 값과 v1 표 2 집계는 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(arXiv 라이선스 CC BY-SA 4.0). 하니스 코드는 MIT이고 이 폴더에는 포함하지 않았습니다(`https://github.com/EleutherAI/lm-evaluation-harness`).
