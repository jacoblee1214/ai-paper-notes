# FuRA 02. 계보, 가까운 대안, 자료

논문 ID는 arXiv API로 제목을 확인했습니다(2026-12-10). 방법의 세부는 각 논문을 직접 읽은 것이 아니라 FuRA 논문 §2의 서술과 알려진 정의에 기댄 것이라 "FuRA 논문이 이렇게 기술한다"로 읽어 주세요.

## 1. 계보

```
LoRA (2106.09685)  ── 저랭크 ΔW = BA
 ├─ 변형: QLoRA(4비트 기저), DoRA(2402.09353, 크기·방향 분리), AdaLoRA, VeRA
 ├─ SVD 초기화: PiSSA(2404.02948, 상위 r), MiLoRA(2406.09044, 하위 r)
 ├─ 스펙트럼 공간에서 학습: Spectral Adapter(2405.13952), SVFT(2405.19597)
 ├─ 높은 랭크: MoRA, RandLoRA(2502.00987, 무작위 기저 + 학습 스케일), BOFT, QuanTA, FourierFT
 ├─ 희소·구조 희소 전체 랭크: S2FT, LIFT(2506.00772)
 └─ 텐서 트레인 어댑터: LoRETTA, LoRTA (모든 코어 학습, ΔW는 저랭크)
Compute Better Spent(2406.06248): 블록 텐서 트레인(BTT) 구조 행렬. 원래 처음부터 학습하는 층의 매개화.
              └──> FuRA: 사전학습 W를 BTT로 무손실 재매개화하고 한 코어를 SVD 기저로 고정
```

## 2. 가장 가까운 대안과의 차이

| 방법 | 매개화 | 갱신의 랭크 | 사영 | 학습 수 (d × d 층) | FuRA와의 차이 |
|---|---|---|---|---|---|
| LoRA(r) | W + BA | ≤ r | 없음(전역) | 2 d r | FuRA는 랭크 상한이 없으나 갱신이 블록별 열 공간에 갇힌다. 표현 가능한 집합이 서로를 포함하지 않는다(`03` §1.4) |
| DoRA(r) | LoRA + 열 크기 벡터 | ≤ r(방향) | 없음 | 2 d r + d | 크기·방향 분리가 FuRA의 별도 S와 닮았다(논문도 같은 취지로 언급) |
| PiSSA(r) | 상위 r 특이 성분으로 BA 초기화, 나머지 잔차 고정 | ≤ r | 학습 갱신은 상위 r 부분공간 중심 | 2 d r | FuRA는 모든 블록 기저를 쓴다. 표 2 행 4(U S² U^T)가 PiSSA꼴이라고 논문이 정리한다 |
| MiLoRA(r) | 하위 r 특이 성분 | ≤ r | 하위 r 부분공간 중심 | 2 d r | 표 2 행 3(공정한 U U^T)이 MiLoRA꼴 |
| Spectral Adapter | 상위 r 특이 벡터를 스펙트럼 공간에서 학습 | ≤ r(랭크 용량 정의를 FuRA가 빌림, 부록 E.2) | 상위 r | ≈ 2 d r | FuRA의 Lemma E.2는 이 랭크 용량 정의를 따른다 |
| SVFT | W = U (Σ + M) V^T, M은 희소 패턴, U, V 고정 | M의 패턴에 따름 | 양쪽 기저 고정 | 패턴의 비영 원소 수 | FuRA는 한쪽 기저(출력)만 고정하고 b x b 밀집 R을 학습한다 |
| RandLoRA(r) | 고정 무작위 기저 + 학습 대각 스케일 | 이론상 전체 랭크 | 없음 | 소량(표 1에서 0.33%) | 표 3·4에서 LoRA와 비슷한 성능(83.28)이라 "랭크만으로 부족하다"는 FuRA의 논거 |
| LIFT(r) | 저랭크 근사 후 주요 가중치만 희소 학습 | 전체 랭크(희소) | 없음 | 6.23%(표 1) | 표 1에서 87.88로 FuRA와 구분되지 않는다(`03` §4.1). gather/scatter 부담을 FuRA 논문이 지적 |
| SVD FT(통제) | W = UΣV^T, U 고정, Σ와 V^T 학습 | 전체 | 직사각일 때만 실질 | d² + d | 순전파가 두 번의 밀집 곱(2 d²)이라 비효율 |
| 전체 미세조정 | W | 전체 | 없음 | d² | |

- **SVD 기반 선행 연구와 FuRA의 핵심 차이** 세 가지: (i) PiSSA, MiLoRA, Spectral Adapter는 **상위 또는 하위 r개 특이 성분**을 골라 저랭크 어댑터로 쓰지만 FuRA는 블록 전체(완전 랭크) 기저를 쓴다. (ii) SVD 기반 초기화는 학습 중 사전학습 부분공간에서 벗어날 수 있는 "소프트 제약"이고 FuRA는 L을 얼려 구조적으로 막는다(논문 §2). (iii) SVFT는 양쪽 기저를 얼리고 중간 행렬(희소 패턴)만 학습하지만 FuRA는 한쪽 기저만 얼린다.
- RLVR에서 PiSSA와 MiLoRA가 떨어지는 점은 "RLVR은 주성분이 아닌 방향으로 학습한다"(arXiv:2511.08567 The Path Not Taken), "RLVR의 PEFT 평가"(arXiv:2512.23165 Evaluating Parameter Efficient Methods for RLVR)를 FuRA가 인용해 설명합니다. 우리는 이 두 논문을 직접 읽지 않았습니다.

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 블록 텐서 트레인(BTT) 매개화, 2코어 | Qiu 외, Compute Better Spent(arXiv:2406.06248) |
| 블록 SVD로 사전학습 가중치를 무손실 분해 | 표준 선형대수. FuRA의 기여는 이 분해를 학습 가능한 PEFT 매개화로 쓴 것 |
| 랭크 용량 R(f; W) 정의 | Zhang, Pilanci, Spectral Adapter(arXiv:2405.13952), 부록 E.2가 인용 |
| 상식 추론 학습·평가 파이프라인(Commonsense-170K, 8과제) | LLM-Adapters(arXiv:2304.01933) |
| 기준선 구성(Full FT, LoRA, DoRA r = 64, LIFT 값) | LIFT(arXiv:2506.00772)의 설정과 값(부록 D.2) |
| GRPO | DeepSeekMath(arXiv:2402.03300)가 인용한 알고리즘 |
| 4비트 NF4 | QLoRA, 학습 가능 코어는 bf16(QFuRA) |
| 시각 지시 튜닝 레시피 | LLaVA-1.5와 DoRA 논문의 설정 |

## 4. 이 저장소와 이웃 저장소의 관련 분석

- `adamw/`: 분리된 weight decay와 갱신 규칙. FuRA의 이득 설명(식 5)이 SGD 한 걸음이라 AdamW에서의 해석을 따질 때 필요합니다(`03` §1.3).
- `muon_scalable/`: 직교화 갱신. 논문이 "AdamW나 Muon이면 σ^p, 1 < p < 2"라고 쓴 부분의 배경입니다.
- `eval_error_bars/`: 군집·짝지은 표준오차와 시드 대 시험 표본 분산 분해. `03` §4의 시험 표본 오차 계산이 같은 관점입니다.
- `fission_grpo/`: GRPO 학습 실험의 시드·표본 점검 사례.

## 5. GitHub와 자료

| 항목 | 값 |
|---|---|
| 저장소 | github.com/yequanzhao/FuRA (master) |
| 프로젝트 페이지 | yequanzhao.github.io/FuRA (응답 200) |
| 라이선스 | README는 새 코드를 Apache-2.0이라 하나 **루트에 LICENSE 파일이 없고** GitHub API 라이선스는 null. 제3자 코드(LLaVA, DoRA 패치 PEFT, LLM-Adapters)는 각 폴더의 LICENSE |
| 별 | 9 (2026-12-10) |
| 만든 날, 마지막 push | 2026-10-06, 2026-12-05(기본 브랜치의 마지막 커밋은 2026-10-15) |
| 분석한 커밋 | `9c68151f3cf81bf6543bf918c011bfd98cf81220` (README: camera-ready header) |
| 크기 | 2.1 MB(API), 추적 파일 251개, `repo/`에 얕게 clone해 정적으로만 읽음(gitignore) |
| 구성 | `fura/`(BTT·SVD·Triton·vLLM), `commonsense/`, `rl/`, `vlm/`, `qfura_commonsense/` |
| 빠진 것 | `dataset/`, `ft-training_set/`, VLM 데이터(TODO_POPULATE), README가 가리키는 `docs/kernel.md`, `fura_kernels` 모듈, 보정 BTT(`compress` 라이브러리) |
| 논문 | arXiv CC BY-NC-SA 4.0 (abs 페이지), PDF 1.7 MB |
