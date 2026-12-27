# 02. 계보와 관계 - Tensor Programs V (μP, arXiv:2203.03466)

읽은 범위: 논문 본문과 부록 B, C, D, F.3, F.4, J(v2). 이후 문헌은 arXiv 초록까지만 읽었습니다(각 줄에 표시). 웹 검색은 쓰지 않았고 arXiv API, NeurIPS 2021 공식 목록 JSON, `gh api`, 공식 코드의 정적 읽기만 썼습니다.

## 1. 구성 요소별 출처 (논문이 밝힌 것)

| 요소 | 출처 (논문 위치) | μP에서의 형태 |
|---|---|---|
| 폭 → ∞ 극한의 분류(abc 매개변수화), 특징 학습 극한 | Tensor Programs IV (Yang & Hu, [57], ICML 2021, arXiv:2011.14522) | μP = 모든 파라미터를 최대로 갱신하는 유일한 특징 학습 매개변수화. 표 3은 [57]의 μP를 재유도한 것(각주 7: 식 (3)은 [57]과 겉모양만 다름) |
| 행렬 법칙(가우시안 행렬과 텐서곱 행렬의 곱 크기) | Tensor Programs III ([56], arXiv:2009.10685) | 부록 J.1의 표 14 |
| SGD 한정 μP | [57] | 이 논문이 **Adam용 표**를 추가(§1 기여) |
| 입력층 fan-out 초기화 | [57]의 표 9. 논문은 fairseq가 기본으로 fan-out 초기화와 √fan_out 곱셈을 이미 구현하고 있다고 지적(§10.3) | 표 3과 표 9의 입력 가중치 |
| 학습률 대 배치 크기 스케일링 | Smith 외(arXiv:1711.00489), Hoffer 외(arXiv:1705.08741), Shallue 외(arXiv:1811.03600), McCandlish 외(arXiv:1812.06162) (§10.3) | 큰 배치에서는 최적 학습률이 거의 상수라 "배치로도 전이된다"는 이 논문 결과와 일관 |
| 학습률 대 폭 | Park 외(arXiv:1905.03776) (§10.3) | NTK 매개변수화·SP에서 정규화가 있으면 법칙이 깨짐. 이 논문은 정규화, Adam, 깊이·시퀀스 길이, BERT·GPT-3까지 확장 |
| 대안 초기화·매개변수화(Glorot, He, Fixup 등) | [5, 13, 16, 26, 40, 59, 60, 66] (§10.3) | 전이 가능성이 아니라 안정성이 목적 |
| HP 튜닝 도구 | 베이즈 최적화, Hyperband, Optuna 등(§10.1, 10.2) | 직교. 프록시 튜닝에 그대로 쓸 수 있다고 논문이 적음 |
| 비교 기준선 | fairseq 기본, Megatron BERT, GPT-3 6.7B(§7) | |

## 2. 이후 계보: 무엇이 바뀌었나

| 갈래 | 대표 | 바뀐 것 | 읽은 범위 | 우리 `04` |
|---|---|---|---|---|
| 깊이 방향 확장 | Tensor Programs VI (Yang, Yu, Zhu, Hayou, arXiv:2310.02244) | 잔차 신경망에서 블록 배율을 포함한 깊이 매개변수화를 분류하고 Depth-μP를 제안. 블록이 깊은 Transformer에는 근본 한계가 있다고 초록에 명시 | 초록 | C6 |
| 깊이 방향(다른 증명) | Bordelon 외 (arXiv:2309.16620) | μP와 잔차 가지 배율 1/√깊이를 결합해 폭·깊이 전이. DMFT 이론 | 초록 | C6 |
| 깊이 방향(LLM) | CompleteP (Dey 외, arXiv:2505.01618) | 깊이 전이와 모든 층의 비게으른 학습을 동시에 만족하는 매개변수화 | 초록 | C6 |
| 단순 유도 | Spectral Condition (Yang, Simon, Bernstein, arXiv:2310.17813) | 가중치와 갱신의 스펙트럼 노름을 √(fan-out/fan-in)로 스케일하면 특징 학습이 되고 μP가 초등적으로 유도됨 | 초록 | C2 |
| 경험 검증 | Lingle (arXiv:2404.05728) | Transformer에서 μ전이가 대부분 설정에서 학습률을 거의 최적으로 전이(최대 10B, 190B토큰). 개선이 필요한 설정도 논의 | 초록 | C3 |
| 매개변수화 대규모 비교 | Everett 외 "Scaling Exponents Across Parameterizations and Optimizers" (ICML 2024, arXiv:2407.05872, 목록 208번) | 정렬 가정을 약화한 이론, 3옵티마이저 x 4매개변수화 수만 모델(26.8B까지). **μP 이외 매개변수화도 전이 가능**, SP용 층별 학습률이 μP보다 낫다고 보고. Adam ε이 올바르게 스케일되지 않으면 기울기 언더플로 → Adam-atan2 | 초록 | C2, C4 |
| 반대편 설명 | "Weight Decay may matter more than muP for Learning Rate Transfer in Practice" (Kosson 외, ICLR 2026 포스터, arXiv:2510.19093, 207번) | μP 스케일링의 가정(입력과 가중치·갱신의 정렬)은 학습 초반에만 성립하고 그 뒤 폭에 걸쳐 갱신 동역학을 안정시키는 것은 weight decay. μP는 사실상 암묵적 학습률 warmup이라 수정된 warmup으로 대체 가능 | 초록. 본문은 [`wd_lr_transfer/`](../../wd_lr_transfer/)에서 읽음(`04` C3·C4, 조건부 확인) | C5 |
| 학습률 스케일링의 비선형성 | "On the Nonlinearity of Learning Rate Scaling for LLM Training" (Yang 외, NeurIPS 2026 스포트라이트, arXiv:2606.29158, 267번) | 22M–707M, 5B–100B토큰에서 최적 학습률이 로그 선형에서 위로 휨. 유효 학습률(정규화 가중치 공간의 스텝)로 바꾸면 곡률이 대부분 사라짐 | 초록 | C7 |
| 단위 스케일링 결합 | u-μP (Blake 외, arXiv:2407.17465) | μP에 Unit Scaling을 결합해 활성·가중치·기울기가 1에서 시작. 기본값이 거의 최적, FP8에서 바로 동작 | 초록 | C8 |
| weight decay 스케일링 | Wang & Aitchison (arXiv:2405.13698) | AdamW 가중치가 업데이트의 EMA라는 관점. 최적 EMA 시간척도(에폭 단위)가 크기에 상관없이 대략 일정 | 초록 | C5 보조 |
| 이 저장소의 관련 분석 | `../small_scale_proxies/` (81번) | μParam(simple)이 LR 민감도를 개선하지 못함(`04` C9) | 그 폴더의 검증 | C9 |
| 이 저장소의 관련 분석 | `../adam/` (82번), `../pre_ln/`, 83번 AdamW | Adam의 ε(`04` C4와 연결), 정규화 위치(pre-LN)가 깊이 전이 조건 | 읽기만 | |



## 4. 코드·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 상태 |
|---|---|---|---|---|---|
| microsoft/mup (공식 PyTorch 패키지) | github.com/microsoft/mup | MIT | 1753 | 2024-07-17(저장소 보관됨, archived). clone한 커밋 19814971 (2023-10-20) | 정적 대조(`04` D) |
| microsoft/mutransformers (HF 모델용 μP 변형) | github.com/microsoft/mutransformers | MIT | 88 | 2022-03-14(보관됨) | 읽지 않음 |
| 논문 PDF | arxiv.org/abs/2203.03466 | arXiv 비독점 배포 라이선스 | - | v2 2022-03-28 | `paper/paper.pdf`(3.2 MB) |
