# 02. 계보와 이후 문헌

이후 문헌의 내용은 2026-12-24에 arXiv API로 받은 제목·초록·comment 필드 수준에서 확인했습니다(본문은 읽지 않음). 초록에 없는 수치는 쓰지 않았습니다. 웹 검색은 0회입니다.

## 1. 계보

```
Vig 외 2020 (인과 매개 분석, 성별 편향)            ─┐
Elhage 외 2021 (회로, 잔차 흐름 분해, induction head) ─┼─ 이 논문(2022-11): 경로 패칭, 평균 ablation,
Olsson 외 2022 (induction head, K-composition)       ─┤   충실도·완전성·최소성, 26헤드 IOI 회로
Meng 외 2022 (인과 추적, ROME)                       ─┘
        │
        ├─ 형식화: Goldowsky-Dill 외 2023 (arXiv:2304.05969, 경로 패칭을 가설 검정 틀로)
        ├─ 자동화: ACDC (Conmy 외, arXiv:2304.14997, NeurIPS 2023 스포트라이트), 어트리뷰션 패칭
        │         (Syed 외 arXiv:2310.10348), AtP* (Kramár 외 arXiv:2403.00745), EAP-IG (Hanna 외 arXiv:2403.17806, COLM 2024)
        ├─ 방법론 비판: Zhang & Nanda (arXiv:2309.16042, ICLR 2024), Heimersheim & Nanda (arXiv:2404.15255),
        │              Miller 외 (arXiv:2407.08734, COLM 2024), Makelov 외 (arXiv:2311.17030)
        ├─ 구성 요소 후속: McDougall 외 (arXiv:2310.04625, Copy Suppression), McGrath 외 (arXiv:2307.15771, Hydra),
        │                 Rushing & Nanda (arXiv:2402.15390, ICML 2024)
        ├─ 일반성: Merullo 외 (arXiv:2310.08744, ICLR 2024), Tigges 외 (arXiv:2407.10827, NeurIPS 2024)
        └─ 평가와 한계: MIB (Mueller 외 arXiv:2504.13151, ICML 2025), Sutter 외 (arXiv:2507.08802, NeurIPS 2025 스포트라이트)
```

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 몫 |
|---|---|---|
| 회로 = 연산 그래프의 부분 그래프 | Elhage 외 2021, Räuker 외 2022 | 특징이 아니라 구성 요소(헤드) 수준으로 정의(§2.1) |
| 경로 패칭 | Vig 외 2020의 활성 패칭을 경로로 일반화 | 알고리즘 1(부록 B)과 직접 효과 실험 설계 |
| 평균 ablation | Nanda & Lieberum 2022의 편향 보정과 비슷하다고 §2.1이 적음 | 위치별로 pABC에서 평균, 0 ablation은 잡음이 크다고 보고 |
| 헤드 클래스 | induction(Olsson 외), 이름 이동(저자 발견) | 7개 클래스 |
| 세 기준 | 이 논문 | 충실도는 일반 개념, 완전성·최소성은 새 정의(§4) |

## 3. 이후 논문이 바꾼 것

| 논문 | 바꾼 것 | 이 논문과의 관계 |
|---|---|---|
| Goldowsky-Dill 외 2023 | 경로 패칭을 "행동이 경로 집합에 국한된다"는 가설을 정량 검정하는 틀로 형식화, 프레임워크 공개 | 알고리즘 1의 형식화 [초록] |
| ACDC (Conmy 외 2023) | 회로 발견의 한 단계(간선 가지치기)를 자동화. 초록은 Greater-Than에서 68/32,000 간선 복원을 보고 | IOI 회로는 자동 복원의 비교 대상으로 쓰임. IOI에서의 수치는 본문에서 확인하지 않음 [초록] |
| Zhang & Nanda 2023 | 평가 지표와 교란 방법(평균, 재표집, 가우스 잡음) 선택이 결과를 크게 바꿈 | 이 논문의 평균 ablation(pABC)은 여러 선택 중 하나 [초록] |
| Heimersheim & Nanda 2024 | noising 대 denoising, 지표 함정을 정리한 튜토리얼 | 백업 헤드의 보이는 방식이 방향에 달림 [초록] |
| Miller 외 2024 | 충실도 점수가 ablation 방식의 사소한 선택에 매우 민감하고 회로가 수행하는 과제가 ablation에 따라 달라짐 | 이 논문의 F(C) 정의 자체가 방법 의존 [초록] |
| McDougall 외 2023 | L10H7(= 10.7, Negative Name Mover)의 역할을 copy suppression으로 설명(영향의 76.9%), 보정 개선 | "hedge" 추측(§3.1)을 구체화하고 IOI 밖에서도 성립함을 보임 [초록] |
| McGrath 외 2023 | 한 층을 지우면 다른 층이 보상하는 Hydra 효과. **dropout 없이 학습한 모형에서도** 발생 | 백업 헤드의 원인을 dropout으로 본 가설(§3.4)이 필요하지 않음 [초록] |
| Rushing & Nanda 2024 | 여러 모형 계열에서 자기 수리가 존재하나 불완전하고 프롬프트마다 잡음이 큼 | 백업의 "일반 현상"을 확인하고 정량 범위를 줌 [초록] |
| Makelov 외 2023 | 부분공간 패칭의 착시: 출력이 바뀌어도 휴면 병렬 경로를 켠 것일 수 있음. IOI를 성공 사례로도 보임 | 패칭 효과 = 원인이 아닐 수 있음 [초록] |
| Merullo 외 2023 | IOI 회로가 더 큰 GPT-2에서도 재현되고 Colored Objects 과제와 헤드의 약 78%를 공유 | 회로의 과제 간 재사용 [초록] |
| Tigges 외 2024 | 회로 구성 요소가 훈련 3천억 토큰과 7천만–28억 파라미터 규모에서 일관되게 나타남 | GPT-2 small 한 점 결과의 일반성 [초록] |
| Hanna 외 2024 (EAP-IG) | 노드 중복도가 높아도 충실도가 낮은 회로가 있음. 충실도를 직접 재야 함 | 이 논문의 충실도 기준을 방법 비교의 중심으로 [초록] |
| MIB (2025) | 회로 위치 찾기 과제를 표준 벤치마크로. 어트리뷰션·마스크 최적화 방법이 우수 | 이 논문의 설계를 평가 표준으로 이어감 [초록] |
| Sutter 외 2025 | 임의로 강력한 정렬 지도를 허용하면 무작위 초기화 언어 모형도 IOI에서 교환 개입 정확도 100% | IOI 과제를 검증 대상으로 쓸 때 무작위 널이 필요함(`dead_salmons/`와 같은 방향) [초록] |

## 4. 이 저장소의 관련 분석

가까운 분석:

- `multiple_mediators/`: 활성 패칭이 재는 양이 NIE = PIE + INT라는 식. 이 논문의 백업 헤드를 OR 위상으로 읽고 활성 패칭의 상호작용 항(INT, xINT)을 다룸. 이 폴더의 `03` §4는 같은 종류의 비가법성을 경로 패칭의 간선 효과에서 주의 패턴 고정 여부로 가르는 토이입니다.
- `induction_heads/`: IOI 회로의 Induction·Previous Token 클래스의 원 정의(prefix matching, copying)와 K-composition. 이 논문은 induction head를 원 기능과 다른 용도(위치 신호)에 쓴다고 보고(§3.3).
- `rome/`: 인과 추적(activation patching의 원형, 세 실행)과 이 논문의 평균 ablation은 같은 계열.
- `dead_salmons/`: 해석 방법이 무작위 네트워크에서도 설명을 낸다는 비판. Sutter 외 2025의 IOI 결과를 사례로 인용합니다.
- `sparse_autoencoders/`: IOI를 인과 특징 평가 과제로 재사용(Cunningham 외).

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2211.00593 | CC BY 4.0 (2026-12-24 확인) | v1만 존재 |
| 공식 코드 | github.com/redwoodresearch/Easy-Transformer | MIT | 별 152, 마지막 push 2024-08-04, 크기 7.3 MB. 분석 커밋 `ea15315`. 이후 TransformerLens로 이어짐 |
| 후속 구현 | github.com/TransformerLensOrg/TransformerLens | MIT | 별 4,189, 마지막 push 2026-12-24 |
| ICLR 2023 페이지 | iclr.cc/virtual/2023/poster/11341 | | 공식 목록 JSON에서 제목·저자 5명·"Accept: poster" 확인 |
