# InternVideo2 (arXiv:2403.15377, ECCV 2024) 분석 노트

*InternVideo2: Scaling Foundation Models for Multimodal Video Understanding* (arXiv v4, 2024-08-14)를 3단계 학습의 GPU 시간·표본당 계산량 산술, 자료 수 정합, 비교 조건(프레임·뷰·교사 자료·미세조정), 본문 표 66칸의 득실표, 표 내부 일관성, 표본 오차, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(논문은 arXiv에 CC BY-NC-SA 4.0으로 올라 있음. arXiv:2403.15377에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 학습, 가중치·데이터셋 다운로드는 하지 않았습니다.** 6B 1단계와 6B 미세조정 체크포인트는 공식 저장소 MODEL_ZOO에 TBD라 공개되지 않았습니다 (`analysis/04`).
- **영상별 결과가 공개되어 있지 않아** 표본 오차는 독립 표본 가정의 z입니다 (`analysis/03` §7).
- **재계산은 모두 CPU로 수 초입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, GitHub·자료 표(라이선스) |
| `analysis/03_analysis.md` | 구조·식 검산, 3단계 계산·자료 산술, 비교 조건, 득실표, 표 일관성, 표본 오차 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조(D1–D13), 주장 검증(C1–C13) |
| `analysis/internvideo2_checks.py` | 재계산(표준 라이브러리), 결과는 `internvideo2_checks_results.json` |
| `analysis/retrieval_protocol_check.py`, `table15_subsets.py`, `flops_meta.py`, `hd_stage_exposure.py`, `eval_sizes_license.py` | 검색 분할 대조, 표 15 평균 부분집합 열거, meta 장치 FLOPs 교차 검산, 지시 학습 자료 노출 정리, 표본 수·라이선스 확인(일부는 저장소에 없는 참고 파일을 읽으며 머리말에 출처가 있음) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
pip install matplotlib
cd analysis && python3 internvideo2_checks.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY-NC-SA 4.0으로 올라 있어 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/OpenGVLab/InternVideo`(`InternVideo2/`)는 Apache-2.0입니다. 읽기만 했고 이 폴더에 코드를 넣지 않았습니다. 대조한 판: `3965eef`. 모델 가중치와 자료의 라이선스는 확인하지 못했습니다.
