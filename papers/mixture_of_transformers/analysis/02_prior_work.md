# 02. 선행·이후 연구와 자료: Mixture-of-Transformers (arXiv:2411.04996)

이 절의 선행 연구 서술은 논문 본문(§1, §7)과 참고문헌에서 읽은 것입니다. 이후 연구는 제목과 초록 수준으로만 확인했습니다. 이 저장소에 있는 분석은 README 인용 카드로 확인했습니다.

## 1. 계보

```
Transformer(`transformer/`) → GShard·Switch(학습된 라우팅 MoE) → Expert Choice(Zhou 외 2022, 이 논문의 MoE 기준선)
        ↘ VLMo(Bao 외 2022, 모달리티별 FFN 전문가) → MoMa(Lin 외 2024, arXiv:2407.21770, 같은 저자군: 이 논문 §3.5는 "FFN만 모달리티별로 분리"한 방식이라고 서술)
Chameleon(`chameleon/`, 이산 이미지 토큰 early fusion) ─┐
Transfusion(`transfusion/`, 연속 패치 + 확산 손실)       ├→ Mixture-of-Transformers(이 논문): Q·K·V·O·정규화·FFN 전부를 모달리티별로, 전역 attention만 공유
                                                         └→ LMFusion(arXiv:2412.15188, 사전학습 LM 위에 이미지용 모듈), BAGEL(arXiv:2505.14683, 이해·생성 전문가의 통합 사전학습; 제목만 확인)
로봇: π0(행동 전문가를 별도 가중치로) · AW-0(코드·영상·행동 전문가의 MoT)
```

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문이 더한 것 |
|---|---|---|
| 모달리티 기준의 결정적 분기 | VLMo(Bao 외 2022), MoMa(Lin 외 2024), CogVLM(Wang 외 2023), 논문 §1·§7.2가 "규칙 기반 라우팅이 학습된 라우팅보다 낫다"는 선행 관찰로 인용 | 분기를 FFN뿐 아니라 attention 투영(Q·K·V·O)과 정규화까지 확장 |
| 전역 self-attention으로 모달리티를 잇기 | Flamingo식 교차 attention과 대비(§2.2 각주 2), Playground v3(Liu 외 2024b)가 같은 방식(DiT 이미지 트랜스포머 + 동결 Llama-3 8B) | 처음부터 학습하는 하나의 구조로 일반화(PGv3·CogVLM은 사전학습 LLM 위에서 학습, §7.2) |
| 밀집 대비 FLOPs 동일 | 구조 자체(토큰당 같은 행렬곱) | 같은 FLOPs 비교 틀과 step-matching 표기 |
| Expert Choice 라우팅 기준선 | Zhou 외 2022 | 모달리티 설정에서 MoE-2x/3x/4x 기준선과 비교 |
| Chameleon·Transfusion·음성 설정 | Chameleon Team 2024, Zhou 외 2024(`transfusion/`), SpiRit-LM(Nguyen 외 2024) | 기존 설정에 구조만 바꿔 넣음 |

- **새로움의 범위:** 구성 요소(모달리티 기준 분기, 전역 attention)는 모두 선행 연구에 있습니다. 새로운 것은 **분리 범위를 attention과 정규화까지 넓힌 것**과 **세 설정에서의 FLOPs 맞춤 비교**입니다. 논문 §7.2가 스스로 "MoT는 MoE 개념을 일반화한다"고 쓰며 차이를 "모든 비임베딩 파라미터를 분리한다"로 한정합니다. 절제(그림 14, §3.5)에서는 FFN 분리만 한 모델(MoMa 방식)이 밀집 대비 더 큰 몫의 이득을 내고, attention 분리가 그 위에 더 작은 추가분(이미지 약 33.3%, 텍스트 약 10%의 FLOPs 절감)을 더한다고 논문이 적습니다.

## 3. 가장 가까운 대안과의 차이

| 대안 | 같은 점 | 다른 점 |
|---|---|---|
| MoMa(2407.21770) | 같은 저자군, 모달리티 기준 분기 | 이 논문 §3.5가 MoMa를 "FFN 모듈만 모달리티별로 분리"한 방식으로 서술하고 그림 14의 "FFN만 분리" 기준선이 이에 해당(MoMa 원문은 읽지 않았고 모달리티 안의 라우팅 방식은 확인하지 않음) |
| Transfusion(`transfusion/`) | 같은 데이터·설정, 이 논문의 Transfusion 실험의 밀집 기준선 | 모든 파라미터 공유 |
| 밀집 + 모달리티 임베딩 | | 파라미터 K배를 쓰지 않는 가장 싼 기준선인데 이 논문에는 없음 |

## 4. 이 저장소의 다른 분석과의 관계

- **`transfusion/`:** 같은 설정의 밀집 기준선이 여기서 나옵니다. 그 분석의 README "쓰임" 절이 적은 "동등 FLOP 비교의 불확실성과 통제 변수"와 이 논문의 "FLOPs-controlled"가 같은 질문(U-Net 파라미터를 FLOPs에 넣는지)으로 이어집니다(`03` §3). 이 논문 쪽 공식 코드는 학습 코드가 없고, `transfusion/`도 같은 Meta 저장소를 "튜토리얼"로만 확인했습니다(`04` D5).
- **`chameleon/`:** 이산 이미지 토큰 설정과 어휘(65,536)의 출처입니다. `03` §1에서 이 어휘로 크기 표 6개가 0.4% 안에서 맞았습니다.
- **`paligemma/`:** VLM 연결 방식의 대조 사례입니다. 이쪽은 이미지 인코더 + 선형 투영 + 하나의 디코더(가중치 공유)이고 MoT는 이미지 토큰도 같은 디코더 구조 안에서 모달리티별 가중치를 가집니다.
- **`flamingo/`, `janus/`:** 모달리티를 잇는 다른 방식(교차 attention, 이해·생성 인코더 분리). MoT는 "같은 시퀀스, 모달리티별 가중치".
- **`gqa/`, `transformer/`:** MoT가 MHA(K·V 헤드 수 = 헤드 수) 가정으로 파라미터를 세는 점(§6.1의 4D²)과 GQA와의 조합은 다루지 않았습니다.
- **MoE 원전 폴더:** 이 저장소에 없습니다(GShard, Switch, Expert Choice, Mixtral 등). 199 DirMoE, 203 DeepSeek-V2가 끝나면 그쪽이 MoE 비교의 기준점이 됩니다. 이 분석의 MoE 비교는 논문 본문의 서술에 기댑니다.

## 5. 이후 문헌(제목·초록 수준)

- LMFusion(arXiv:2412.15188): 사전학습 LM에 이미지 모듈을 붙이는 방식으로, 처음부터 학습하는 MoT와 대비됩니다(제목만 확인).
- BAGEL(arXiv:2505.14683, "Emerging Properties in Unified Multimodal Pretraining"): 이해와 생성의 전문가를 나눈 통합 사전학습으로 알려져 있으나 원문을 읽지 않았습니다.

## 6. 자료 표

| 자료 | 주소 | 라이선스 | 상태 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2411.04996 (v2, 48쪽) | arXiv nonexclusive-distrib 1.0 | `paper/paper.pdf` 15.6 MB |
| TMLR 게재 | openreview.net/forum?id=Nu6N69i8SB, jmlr.org/tmlr/papers/ | | 공식 목록에서 제목·저자 확인(2026-12-27) |
| 공식 저장소("playbook") | github.com/facebookresearch/Mixture-of-Transformers | BSD-3-Clause | 별 320, 마지막 push 2025-09-13, 커밋 `2ba51c0`, 작업 트리 약 1 MB, 파일: README, `src/` 3개(attention, FFN, utils), LICENSE |
| 기준선 코드, 학습 코드, 체크포인트 | 없음 | | 논문·저장소 어디에도 공개 링크가 없음 |
