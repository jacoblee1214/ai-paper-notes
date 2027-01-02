# InstructGPT (arXiv:2203.02155) 분석 노트

Ouyang 외 19명(OpenAI)의 *Training language models to follow instructions with human feedback*(NeurIPS 2022 포스터)를 구현 모드로 분석한 노트입니다. 보상 모델의 쌍 비교 손실(식 1)과 토큰별 KL 벌점·사전학습 혼합 목적(식 2)을 어휘 3, 길이 3의 마르코프 표 정책(27개 시퀀스 전수 열거)에서 PyTorch CPU float64로 검산했고(갱신은 한 스텝에서 10스텝, pytest 43개) 논문 표와 그림 1·3의 PDF 벡터에서 읽은 값을 다시 계산하고, 공개 출력 표본 CSV의 길이 통계를 냈습니다. 학습, 모델 추론, 가중치·데이터 사용, API 호출, 공식 저장소 실행은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2203.02155, 공식 저장소는 github.com/openai/following-instructions-human-feedback이며 모델 카드와 출력 표본만 있습니다).

## 결과 요약

- 식 (1)의 손으로 유도한 기울기는 autograd와 1e-12 안에서 같고 응답별 기울기의 합이 0입니다. 보상이 모두 같으면 손실은 K와 무관하게 log 2이고, 쌍을 섞으면 K = 9 프롬프트가 K = 4 프롬프트의 6배 가중을 받습니다. 묶음 방식의 순전파 절약 배수는 K − 1입니다.
- 토큰별 KL 벌점의 합은 식 (2)의 시퀀스 항과 같고, 로그비를 보상으로 넣은 정책 기울기가 정규화 목적의 정확한 기울기입니다(1e-16). 참조 정책에서 KL의 기울기가 0이라 첫 스텝은 β와 무관하고, 스텝 폭을 2배로 하면 KL은 약 4배입니다. 식 (2)의 최적해는 π_ref exp(R/β)입니다.
- "1.3B가 175B GPT-3보다 선호됨"은 175B SFT 기준선을 거친 간접 비교(그림 1 벡터에서 읽은 승률 0.527 대 0.240, Bradley–Terry 암시 직접 승률 0.78)입니다. 식 (2)의 기준 정책은 평가용 SFT가 아니라 PPO 초기화 모델이고, RM 초기화가 본문과 부록 C.2에서 다릅니다.
- 보고된 ±3% 구간의 암시 표본 수는 544로, 검정 프롬프트 3,196개가 독립일 때의 ±1.24%보다 넓습니다. GPT-3의 6ND 계산량은 3,646 petaflops/s-일로 논문의 3,640과 맞습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1–C15와 논문 내부 대조 D1–D9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py`, `test_followup.py` | 구현과 pytest 43개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 03의 수치를 만드는 스크립트와 결과 |
| `analysis/r4_digitize_fig1_fig3.py`, `r5_length_stats.py`와 `_results.json` | 후속 계산의 스크립트와 결과(원문 PDF의 `paper/paper.pdf`와 공개 표본 CSV `repo/automatic-eval-samples/`를 제자리에 두면 다시 돌릴 수 있음, 결과 JSON에는 길이·비율만 있고 응답 텍스트는 없음) |

## 재실행

```bash
pip install torch numpy pytest pymupdf
cd analysis
python3 -m pytest -q -p no:cacheprovider
python3 run_checks.py
# 후속 계산: paper/paper.pdf(원문)와 repo/automatic-eval-samples/(공식 저장소의 출력 표본)가 있어야 함
python3 r4_digitize_fig1_fig3.py   # pymupdf 필요
python3 r5_length_stats.py
```

## 출처와 라이선스

- 논문: arXiv 2203.02155v1, arXiv 비독점 배포 라이선스(CC가 아님). 표 수치는 논문 PDF에서 옮긴 값이고 그림 1·3의 값은 PDF 벡터 도형에서 읽은 값입니다(눈금 보정 잔차 3e-5 이하, 오차 막대는 95% 구간).
- 이 폴더의 구현은 논문 식으로 직접 짰습니다.
