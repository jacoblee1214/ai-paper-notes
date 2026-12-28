# Base Models Know How to Reason, Thinking Models Learn When (arXiv:2510.07364) 분석 노트

Venhoff 외(ICML 2026 스포트라이트)를 검증 모드로 분석한 노트입니다. 저자가 공개한 결과 파일(219개, 19 MB)로 표 1·3과 그림 4를 다시 계산하고, 공식 코드(`cvenhoff/thinking-llms-interp`, 커밋 `e9fd2d9`)는 정적으로만 읽었습니다. 구간은 닫힌 식(윌슨, 델타법)이고 부트스트랩은 쓰지 않았습니다. **모델 추론, 학습, 가중치 다운로드, API 호출, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 차트인 논문 그림 3, 4를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF와 저자 결과 파일은 넣지 않았습니다(arxiv.org/abs/2510.07364).

## 검증 결과 (요약)

- 표 1의 27칸은 공개 결과와 0.05점 안에서 일치합니다. RL 12칸 평균 회복 76.4%, SFT 12칸 8.5%(초록의 11%는 QwQ 포함 15칸 10.7%와 맞음). 보류 혼합에서 RL 세트의 최악 평균 45.2%가 SFT 선택 평균 8.4%보다 높습니다.
- 하이브리드는 매 단계 추론 모델을 함께 돌려 위치와 범주를 정하고(코드 확인) 그 정보 용량(120-1,340비트)이 답 엔트로피(3-13비트)보다 큽니다. 기반 단독 게이트 대조가 없습니다.
- 무작위 범주만으로 RL 쌍이 20-28%를 회복해 SFT 평균(8.5%)보다 높고, 조향 토큰 비율과 회복률의 스피어만은 -0.70입니다. 같은 기반의 비교는 32B 한 쌍입니다.
- 같은 QwQ-32B MATH500 쌍이 v1에서 91%, v4에서 14.3%이고, GSM8K 틈은 프롬프트만으로 83%가 메워지는 규모입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이웃 분석, 코드·자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 문항 오차, 시드·선택, 소거, 버전 비교 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C13 |
| `analysis/base_thinking_checks.py`, `*_results.json` | 재계산 스크립트와 결과 |
| `analysis/r7_holdout_line.py`, `r8_taxonomy.py` | 보류 혼합 예측선, 부록 G 범주 이름 묶음 비교(결과 JSON 포함) |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 3, 4와 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/base_thinking_checks.py && python3 analysis/plot_figs.py
```

재계산은 CPU 1초 안팎, 메모리 약 12 MB입니다(numpy, matplotlib). 저자 결과 파일(저장소 `artifacts/mlp_eval_*`와 `selection.json`, 커밋 `e9fd2d9`)을 `data/artifacts/` 아래 같은 경로로 두면 전체가 계산되고, 없으면 논문 표의 인쇄값만 계산합니다. 공식 저장소에는 라이선스 파일이 없어 저자 자료는 넣지 않았고 파생 수치만 넣었습니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 인용한 외부 값은 해당 논문의 수치입니다: Qwen2.5 기술 보고서(arXiv:2412.15115) 표 3의 4샷 GSM8K·MATH.
