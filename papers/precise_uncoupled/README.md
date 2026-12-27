# Precise but Uncoupled (arXiv:2607.15388, NeurIPS 2026 메인 트랙) 분석 노트

저자가 공개한 문항별 결과와 에피소드 행으로 표를 다시 계산하고, 문항 짝지음 McNemar와 Holm으로 검정하고, 공개 코드를 정적으로 대조한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 설계, 지표 정의, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보와 자료 정보 |
| `analysis/03_analysis.md` | 표 재계산, 검정, 업테이크 정의 감사, 개입, 교차 모델 |
| `analysis/04_code_verification.md` | 논문과 공개 코드·데이터 대조(D1–D14) |
| `analysis/recompute.py`, `recompute_results.json`, `make_figures.py` | 재계산과 그래프 |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

저자 데이터(HF `AgentsSci/NeurIPS26_Precise-but-Uncoupled`의 `data/outcomes.parquet`, `coupling_metrics.parquet`, `problems.parquet`, `evaluator_replay.parquet`, `derived/matrix_2x5_precise_uncoupled_strict.csv`)를 `data/`에 두고 저자 저장소(`ChihHsuan-Yang/NeurIPS26_Precise-but-Uncoupled`)를 `repo/`로 clone합니다.

```bash
python3 -I analysis/recompute.py
python3 -I analysis/make_figures.py
```

## 출처와 라이선스

- 논문: arXiv 비독점 배포 라이선스(abs 페이지 확인). 그림은 넣지 않았습니다.
- 저자 코드는 Apache-2.0이며 이 폴더에 넣지 않았고 실행하지 않았습니다.
- 저자 데이터는 composite 라이선스(MaScQA 비상업, LAB-Bench 동일조건·학습 금지 요청)라 이 폴더에 넣지 않았습니다.
