# 02 계보와 자료: Why Transformers Need Adam (arXiv:2402.16788)

이후 문헌은 arXiv 초록과 메타데이터(API)로 찾았고(2026-12-27), 이 논문 외에 Tomihari·Sato, Kunstner 외 2024, Adam-mini는 같은 날 PDF 본문의 해당 절·표까지 읽었습니다(읽은 범위는 `04`). 나머지 이후 문헌은 초록 수준입니다.

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서의 사용 |
|---|---|---|
| SLQ(확률적 Lanczos 구적법) | Bai·Fahey·Golub 1996([7]), Ghorbani 외 2019(arXiv:1901.10159) | 대형 모델의 Hessian 스펙트럼 추정. 부록 C.2, D.1 |
| 전체 Hessian 밀도(bulk + outlier) | Sagun 외, Papyan, Ghorbani 외 | 그림 1. 블록 단위로 쪼갠 것이 새로움 |
| Hessian이 거의 블록 대각 | Collobert 2004 | §2.3, 그림 2(a). 이 논문의 그림 2(b–d)는 8뉴런 MLP |
| SGD가 Transformer에서 나쁨 | Liu 외 2020(arXiv:2004.08249)의 불안정 서술, Zhang 외 2020(arXiv:1912.03194, 두꺼운 꼬리 잡음), Kunstner 외 2023(arXiv:2304.13960, 잡음이 주 요인이 아님) | 관련 연구 절의 비교 대상. ViT에서도 SGD가 나쁘다는 증거로 Xiao 외 2021([92]) 인용. 풀배치 격차는 Chen·Kunstner·Schmidt 2021([14]) |
| 이차 함수 GD 하한 | Nesterov, Introductory Lectures on Convex Optimization([63], 2013판) | 명제 1(식 5) |
| Adam 상수 LR 비수렴 | Da Silva·Gazeau 2020, Bock·Weiß 2019 | 명제 2 |
| Adam 분석 틀(cost-to-go와 개선량의 비) | Sun·Ye 2021([80], 순환 좌표 하강의 최악 복잡도)의 증명 틀 | 정리 1(부록 E.2) |

## 2. 계보: SGD 대 Adam 격차의 설명들

| 갈래 | 대표 논문 | 설명하는 것 | 이 논문과의 관계 |
|---|---|---|---|
| 잡음 | Zhang 외 2020(arXiv:1912.03194) | 언어 과제의 확률적 기울기 잡음이 두꺼운 꼬리라 SGD가 불리 | 이 논문이 풀배치 격차(Kunstner 외 2023, Chen 외)를 들어 반박 |
| 부호 하강 | Kunstner 외 2023(arXiv:2304.13960) | 배치가 커질수록 Adam이 낫고 격차는 잡음이 아님. 부호 하강이 비슷 | 이 논문은 좌표별 학습률로 설명. 둘 다 Adam을 좌표별 척도 불변성으로 봄 |
| 방향 날카로움 | Pan·Li 2023(arXiv:2306.00204) | SGD 갱신 방향의 날카로움이 큼. 일부 좌표가 원인, 좌표별 클리핑으로 개선 | 이 논문이 인용. 이질성(블록 단위)과 날카로움(좌표 단위)은 다른 눈금 |
| 클래스 불균형 | Kunstner 외 2024(arXiv:2402.19449, NeurIPS 2024) | 두꺼운 꼬리 클래스 분포에서 희귀 단어의 손실이 SGD에서 느리게 줄어듦. 선형 모델에서도 재현 | 이 논문의 "Transformer 구조" 설명과 경쟁. 데이터 분포가 원인이라는 주장 |
| ℓ∞ 기하 | Xie 외 2024(arXiv:2410.08198) | Adam이 ℓ∞ 기하의 매끄러움을 활용 | 좌표별 적응의 이론적 이유 중 다른 설명 |
| 간단화 변형 | Orvieto·Gower 2025(arXiv:2505.21829, NeurIPS 2025) | 부호 모멘텀은 SGD보다 빠르지만 Adam에 못 미침, β1 = β2가 거의 최적 | 좌표별 척도뿐 아니라 모멘텀 구조도 필요하다는 증거 |
| **블록 이질성(이 논문)** | Zhang 외 2024 | 블록별 Hessian 스펙트럼 차이 + 이차 함수 이론 | |
| 기울기 이질성 | Tomihari·Sato(arXiv:2502.00213, TMLR 2026) | 블록 간 기울기 노름 변동이 Hessian 이질성과 함께 SGD를 해침. 부호 기반 방법은 덜 민감 | 이 논문의 후속·보완 |
| 적용 | Adam-mini(Zhang 외, arXiv:2406.16793) | Hessian 구조로 파라미터 블록을 나누고 블록당 학습률 하나만 쓰는 옵티마이저. AdamW 대비 메모리 50 % 감소 | 같은 저자. 이 논문의 블록 관점을 실제 옵티마이저로 옮김 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `adam/` | Adam의 갱신 규칙과 Reddi 외 반례 산술. 이 논문의 β2 = 1 가정과 명제 2는 그 폴더의 "β2가 큰 경우 수렴과 비수렴" 서술을 이차 함수에서 다시 보는 것. 이 폴더 `03` §2도 같은 형태의 고정 전처리기 산술 |
| `adamw/` | 이 논문은 AdamW를 실험에 쓰고 이론은 weight decay 없는 Adam만 다룸 |
| `muon_scalable/`, `muon_heavy_tail/` | Muon은 행렬(블록) 하나에 직교화 갱신을 적용하므로 "블록 단위 처리"의 한 형태. 이 논문의 블록 이질성은 Muon이 왜 AdamW보다 나을 수 있는지에 대한 간접 설명 후보이지만 어느 논문도 둘을 직접 잇지 않음 |
| `fantastic_optimizers/` | 조정된 AdamW 대비 이득이 1.1–1.4배. 이 논문의 SGD 비교는 SGD LR만 8–11개 돌리고 Adam은 하나(그림 11) |
| `soap/` | 전처리기가 블록(행렬) 단위 고유기저로 확장되는 방향. 블록 대각 가정을 쓰는 점이 같음 |
| `schedule_free/`, `wsd_scaling/`, `wd_lr_transfer/` | 같은 묶음. 이 논문에서 학습률 일정은 코사인(비전)이고 SGD 대 Adam 비교에서 일정 효과는 분리되지 않음 |
| `mup/` | μP는 층별 학습률 배율(폭에 따른)로 블록 이질성의 일부를 다룸. 이 논문은 μP를 언급하지 않음 |
| `transformer/`, `bert/`, `vit/` | 비교 대상 아키텍처의 정의 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 논문 | arxiv.org/abs/2402.16788 | **CC BY 4.0**(abs 페이지, 2026-12-27 확인) | - | v4 2024-10-21 | PDF에 회사 저작권 고지 없음 |
| 공식 코드 | github.com/zyushun/hessian-spectrum | 저장소 루트에 없음(GitHub API가 license를 돌려주지 않음). `language_models/`는 nanoGPT의 MIT 사본, `vision_models/`는 MIT 사본 | 67 | 2025-03-11 | 커밋 `2f20a39`. 총 1.3 MB. **SLQ 추정만 있고 JS 거리, 이차 함수 사례, SGD 대 Adam 비교 코드가 없음** |
| Adam-mini | github.com/zyushun/Adam-mini | GitHub API가 license를 돌려주지 않음 | 465 | 2025-05-13 | 이 논문의 후속 구현(2026-12-27 `gh api`) |
| 학회 | neurips.cc/virtual/2024/poster/94790 | - | - | - | NeurIPS 2024 포스터 |

## 5. 이후 문헌이 이 논문을 어떻게 다루는가(요약, 상세는 `04`)

- 블록·기울기 이질성의 확장과 반론: Tomihari·Sato(Hessian 이질성에 기울기 이질성을 더해야 함), Kunstner 외 2024(데이터의 클래스 불균형이 원인일 수 있음), Orvieto·Gower 2025(좌표별 척도만으로 부족).
- 실용 후속: Adam-mini(블록당 학습률 하나로 충분).
