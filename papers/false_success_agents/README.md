# From Confident Closing to Silent Failure (arXiv:2606.09863, ICML 2026 워크숍 FAGEN) 분석 노트

거짓 성공(에이전트가 완료를 말했지만 채점은 실패)을 τ²-bench와 AppWorld에서 센 논문의 인쇄된 수치를 다시 계산하고, 공식 τ²-bench 2025 결과 파일에 논문의 정규식을 적용해 점검한 자료입니다. 코드·라벨·궤적이 공개되어 있지 않아 논문 수치는 재현하지 못했습니다. 논문 그림은 넣지 않았고 그래프는 모두 다시 그렸습니다. 원문은 arXiv:2606.09863에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 스크립트는 표준 라이브러리와 scipy만 쓰며 1초 안에 돕니다(그래프만 matplotlib).
- **논문의 궤적은 공개되지 않았고** 우리가 쓴 τ² 결과 파일(gpt-4.1, o4-mini, claude-3.7, gpt-4.1-mini, 2025-06)은 논문의 8개 모델과 겹치지 않습니다.
- **재현하려면** 리더보드 궤적과 라벨, 판정자 호출, DeBERTa 학습(GPU)이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 결과, 주장 A1-A9 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 정의, 산술, 도메인 차이, 이관 구성, 탐지기 기준선, 판정자, 표 6, AppWorld |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10, 내부 불일치 I1-I8 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
# 입력: τ²-bench 공식 결과 JSON을 시행별로 줄인 요약 파일(과제, 시행, reward, db_match, 도구 호출 이름, 마지막 에이전트·사용자 메시지)
python3 -I analysis/recompute.py <요약 파일 폴더>
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
