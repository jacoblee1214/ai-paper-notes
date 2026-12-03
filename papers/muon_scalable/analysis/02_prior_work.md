# 02. 계보와 관련 연구

## 1. 계보

| 줄기 | 대표 | 이 보고서와의 관계 |
|---|---|---|
| 적응형 일차 옵티마이저 | Adam(Kingma·Ba 2015), AdamW(Loshchilov·Hutter 2019) | 기준선이자 weight decay 분리의 출처. 갱신 RMS를 AdamW에 맞추는 것이 기법 2의 목적 |
| 행렬 구조를 쓰는 옵티마이저 | Shampoo 계열, SOAP(Vyas 등 2025), Sophia(Liu 등 2024), MARS(Yuan 등 2024) | 참고문헌에 열거만 하고 비교하지 않음(표 없음) |
| 직교화 갱신 | Muon(K. Jordan 등 2024, 블로그와 코드), Bernstein·Newhouse 2024(Old Optimizer, New Norm, arXiv:2409.20325) | 갱신 규칙과 NS 계수는 Jordan 것을 그대로 씀. 보고서의 기여는 규모 확대 |
| 노름 제약 최속 하강 | Bernstein·Newhouse 2024, Pethick 등 2025(arXiv:2502.07529), Cesista 2024 | Muon을 스펙트럼 노름 하의 최속 하강으로 해석(§2.1). Pethick 등과 You 2025는 같은 갱신 크기 문제를 동시에 논의했다고 각주 4가 밝힘 |
| 규모 확대 방법론 | Kaplan 등 2020, Hoffmann 등 2022, DeepSeek LLM(Bi 등 2024) | 부록 B의 AdamW 기준선 스케일링 법칙 탐색의 틀 |
| 분산 학습 | ZeRO-1(Rajbhandari 등 2020), Megatron-LM(Shoeybi 등 2020) | 분산 Muon의 기반. 구현은 Megatron-LM PR로 공개한다고 함(저장소에는 없음) |
| 모델 | DeepSeek-V3-Small 구조(DeepSeek-AI 2024), Kimi k1.5(데이터) | Moonlight의 구조와 데이터 출처 |

## 2. 구성 요소별 출처

- **NS 반복과 계수 (3.4445, −4.7750, 2.0315):** Jordan 등 2024에서 가져옴(§2.1).
- **weight decay를 Muon에 넣는 것:** 각주 2가 "동시기 Muon 구현의 커밋과 토론"을 인용. 새 기법이라기보다 AdamW의 분리된 weight decay를 옮긴 것.
- **모양에 따른 갱신 크기 보정:** 각주 4에 따르면 Jordan 구현은 max(1, A/B)^{1/2}로 보정하며, 두 번째 차원이 같은 행렬에서는 이 보고서의 √max(A,B)와 전체 상수 배만 다름. Pethick 등 2025와 You 2025가 동시기에 같은 문제를 다뭄.
- **새로 한 것:** (a) 0.2·√max(A,B)로 AdamW와 하이퍼파라미터를 공유하는 설계, (b) 갱신 RMS 스윕(표 8), (c) 분산 Muon 알고리즘 1, (d) 5개 크기 스케일링 법칙 비교, (e) Moonlight 학습과 공개.

## 4. 이후 옵티마이저 논쟁과의 관계

아래 논문은 아직 깊게 분석하지 않았고, 목록의 한 줄 설명(초록 수준)에 의존합니다. 본문은 읽지 않았으므로 인용하기 전에 원문을 확인합니다.

| 논문 | 학회 표기 (공식 채택 목록 확인) | 이 보고서의 어느 주장과 맞닿는가 |
|---|---|---|
| Fantastic Pretraining Optimizers and Where to Find Them (arXiv:2509.02046) | ICLR 2026 포스터 | 옵티마이저 10종을 다시 공정하게 조정해 비교하면 AdamW 대비 이득이 모델이 커질수록 줄어든다는 요약(초록 미확인). C4 "약 2배"와 정면으로 겨루는 쪽. 이 보고서는 Muon의 하이퍼파라미터를 AdamW 최적값에서 그대로 가져왔고(§3.2) AdamW는 격자 탐색했으므로(부록 B), 조정의 비대칭이 어느 쪽에 유리한지가 쟁점. **80번(`../fantastic_optimizers/`) 결과:** Muon을 따로 조정하면 8x에서 130M 1.41배, 1.2B 1.10배이고 1.2B 값은 손실 잡음 안이다. 두 논문의 AdamW 학습률이 다르다(이 보고서 8.3e-4–9.5e-4, 80번 2e-3–8e-3). 차이의 가장 큰 원인 후보는 기준선 학습률이지만 분해 실험은 어느 쪽에도 없다 |
| Benchmarking Optimizers for LLM Pretraining (arXiv:2509.01440) | NeurIPS 2026 E&D 트랙 포스터 | 같은 설정에서 최근 옵티마이저를 다시 비교한 벤치마크(초록 수준). C4와 표 4의 독립 대조 후보 |
| The Polar Express (arXiv:2505.16932) | ICLR 2026 구두 | NS 반복을 GPU에 맞는 최적 다항식으로 바꾸는 수치해석 논문(초록 수준). `03` §2에서 확인한 "f(1) = 0.70, 특이값이 [0.68, 1.13]을 맴돈다"는 성질이 바로 개선 대상 |
| NorMuon (arXiv:2510.05491) | ICML 2026 스포트라이트 | Muon 출력에 뉴런별 정규화를 더해 Adam의 적응성과 합침(초록 수준). 이 보고서의 "갱신 RMS 맞춤"을 행렬 전체 한 개 상수에서 뉴런별로 확장하는 방향 |
| Deconstructing What Makes a Good Optimizer (arXiv:2407.07972), Scaling Exponents Across Parameterizations and Optimizers (arXiv:2407.05872) | ICLR 2025, ICML 2024 | 조정만 잘하면 옵티마이저 차이가 작다는 비교(초록 수준). 이 보고서보다 앞선 대조 |

## 5. 자료 표

| 항목 | 값 |
|---|---|
| 코드 | github.com/MoonshotAI/Moonlight, MIT, 별 1,564, 마지막 push 2025-08-03, 커밋 `c2ad5b20c605`, clone 6.3 MB. 내용은 README, `examples/toy_train.py`(Muon 클래스와 Qwen2 소형 모델 학습 예제), 논문 사본 `Moonlight.pdf`(arXiv v1과 본문 동일), `Moonlight_intermediate_checkpoints.pdf` |
| 모델 | HF `moonshotai/Moonlight-16B-A3B`(사전학습), `-Instruct`. MIT. `config.json`만 읽었고 가중치는 받지 않음 |
| 중간 체크포인트 | Google Drive 링크(`Moonlight_hf_step_XX`, `Moonlight_adam_hf_step_XX`). 받지 않음 |
| 분산 Muon | 저장소에 없음. README가 NVIDIA/Megatron-LM PR #1428을 가리킴(열어 보지 않음) |
| 논문 | arXiv 비상업·비수정 라이선스(CC BY-NC-ND 4.0), 2025-02-24 v1, 저널 기재 없음 |
| 학회 | ICLR 2025·2026, ICML 2025·2026, NeurIPS 2025·2026 공식 채택 목록 6개를 제목으로 대조해 없음 |
