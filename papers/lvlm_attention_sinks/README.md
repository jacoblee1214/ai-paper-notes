# When Sinks Help or Hurt (arXiv:2604.03316) 분석 노트

*When Sinks Help or Hurt: Unified Framework for Attention Sink in Large Vision-Language Models*(Choi 외, ECCV 2026 스포트라이트)를 저자가 공개한 집계 CSV(`analysis/released_data/`, 저자 저장소 `JH-GEECS/lsg_public`, Apache-2.0 사본)와 논문의 인쇄 표로 다시 계산한 자료입니다. 표 1·S3·S10의 값은 CSV와 일치합니다. 점검한 것은 MMStar 기준선 집계 불일치(셀 micro, 기준선 l2 macro), 오라클 격자의 개입 없음 점 부재, 층·에포크의 시험 선택, 입력과 무관한 상수 게이트 대조, 탐침의 일반 토큰 기준입니다. **모델 호출, 추론, 학습, 가중치·벤치마크 내려받기, 공식 코드 실행은 하지 않았습니다.** 논문은 CC BY-NC-ND 4.0이라 논문 그림은 넣지 않았고 그래프는 모두 CSV로 다시 그렸습니다. 원문은 arxiv.org/abs/2604.03316(분석 판 v4)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 C1-C13, 한계, 판본 v1-v4 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_claim_verification.md` | 주장 검증과 논문 대 코드·자료 차이 D1-D8 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 (1초 미만, 메모리 13 MB) |
| `analysis/released_data/` | 저자 공개 집계 CSV 사본과 Apache-2.0 라이선스 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

MMStar 기준선 상수는 L28-31 중앙값으로 추정한 값이며 문항별 재집계가 아닙니다. 층 선택 점검의 표준오차는 불일치율을 가정한 근사입니다(문항별 로그가 공개되지 않았습니다).

## 출처와 라이선스

논문은 CC BY-NC-ND 4.0입니다. `analysis/released_data/`의 CSV는 저자 저장소(Apache-2.0)에서 가져온 사본이며 라이선스 파일을 함께 두었습니다.
