# 02. 계보와 이후 문헌

## 1. 계보

```
Sohl-Dickstein 2015 ─ DDPM 2020 (VP, ε-예측, 1/σ² 가중)        ┐
Song & Ermon 2019 NCSN (VE, σ 기하열) ─────────────────────────┤
Score SDE 2021 (VP/VE SDE, 확률 흐름 ODE, 오일러 풀이기) ────────┼─→ EDM 2022: 식 1–4와 표 1로 한 틀에 정리
DDIM 2021 (σ = t와 s = 1에 해당하는 결정적 표집) ────────────────┤   · 헌 2차 풀이기 + ρ 격자
iDDPM 2021 (코사인 격자, 학습 분산) + ADM 2021 (네트워크) ───────┘   · 알고리즘 2 (churn)
                                                                     · 전처리 c_skip, c_out, c_in + λ
            ┌─────────────────────────────────────────────────────── · 로그정규 σ + 비누설 증강
            ▼
 EDM 후속: DPM-Solver(++) (풀이기), Align Your Steps (일정 최적화), Consistency Models/ECT (EDM 꼴 매개화와 헌 교사),
           EDM2 (학습 동역학, 2312.02696), Autoguidance (2406.02507), SD3 (손실 가중 비교, 로그정규 시간 표본)
```

## 2. 구성 요소별 출처

| EDM의 요소 | 논문이 밝힌 선행 | EDM이 바꾼 것 |
|---|---|---|
| 확률 흐름 ODE(식 1) | Song 외 2021 [49] | 유도를 σ(t)와 s(t)로 일반화(식 4, 부록 B.1–B.2). 순서를 ODE 먼저로 뒤집음 |
| σ(t) = t, s(t) = 1 | DDIM [47]과 같은 선택 | 근거를 곡률 논증으로 제시(그림 3), VP와 VE에도 적용해 성능이 오름(그림 2) |
| 헌 2차 풀이기 | Jolicoeur-Martineau 외 2021 [24](적응형 SDE 풀이기) | 고정 격자, 알고리즘 1, 마지막 스텝 오일러 |
| 시간 격자 식 5 | VE의 등비열은 ρ → ∞ 극한(부록 D.1 각주 18) | 다항 격자 ρ = 7 |
| 확률적 표집(식 6) | Song 외 2021 [49], Zhang & Chen [58], Huang 외 [20]의 SDE 일반화 | 상승한 상태에서 평가하는 churn 알고리즘 2와 실용 보정 |
| 스킵 연결 전처리 | Salimans & Ho 2022 [44], Dockhorn 외 [10], Vahdat 외 [53]의 신호·잡음 혼합 매개화 | 분산 1 요건에서 c_skip 유도(식 131) |
| 손실 가중, 잡음 분포 | Choi 외 2022 P2 [6](동시 연구, λ만 다룸) | λ와 ptrain을 함께 바꿈 |
| 증강 | Karras 외 2020 [25] (GAN용) | 조건 입력으로 누설 방지 |

## 3. 가까운 대안과 이후 논문(초록 수준 확인)

| 논문 | 관계 | 확인한 내용(출처) |
|---|---|---|
| DPM-Solver (Lu 외, arXiv:2206.00927, NeurIPS 2022) | EDM과 같은 시기의 표집 가속 | 선형 항을 해석적으로 풀고 지수 가중 적분으로 정리한 고차 풀이기, 약 10 스텝(초록). EDM 본문이 동시 연구로 인용([32]) |
| DPM-Solver++ (arXiv:2211.01095) | 가이드 표집용 | 초록 수준 확인만 |
| Consistency Models (Song 외, arXiv:2303.01469, ICML 2023) | 증류 교사의 PF-ODE를 EDM 틀에서 사용 | 이 저장소에서 원문 미확인. 초록은 확산 모델 증류와 독립 학습 양쪽을 제시 |
| Improved Techniques for Training CMs (iCT, arXiv:2310.14189) | 일관성 학습의 개선 | 초록 수준 |
| Consistency Models Made Easy (ECT, arXiv:2406.14548) | 확산 모델을 일관성 모델의 특수 경우로 보고 사전학습 확산 모델에서 미세조정 | 초록 수준 |
| Analyzing and Improving the Training Dynamics of Diffusion Models (EDM2, Karras 외, arXiv:2312.02696) | 저자들의 후속. ADM 구조를 바꾸지 않고 층에서 활성, 가중치, 갱신 크기를 보존하도록 재설계 | ImageNet-512 FID 2.41 → 1.81(결정적 표집)(초록). 같은 "크기 보존" 철학을 네트워크 전체로 확장. **본문과 공식 코드를 읽음(2027-01-02):** 전처리 네 식과 λ(σ)는 EDM 그대로이고 잡음 분포, 손실(불확실성 가중), 옵티마이저, EMA, 층이 바뀜(`03` §7.2, `04` C17) |
| Guiding a Diffusion Model with a Bad Version of Itself (autoguidance, arXiv:2406.02507, NeurIPS 2024) | 저자들의 후속 | 작고 덜 학습된 자기 자신으로 안내. 이 저장소의 `../classifier_free_guidance/` `04` C6에 이미 정리 |
| Align Your Steps (Sabour 외, arXiv:2404.14507) | "시간 격자를 손으로 고른다"는 EDM 식 5의 가정에 대한 대응 | 초록: 기존 문헌이 손으로 만든 휴리스틱에 의존, 풀이기별 최적 일정을 제안 |
| On the Importance of Noise Scheduling (Chen, arXiv:2301.10972) | EDM §6의 "고해상도에서는 재조정 필요"와 같은 방향 | 초록: 최적 일정이 과제에 따라 다르고 이미지가 커질수록 더 잡음 쪽으로 이동, 입력 배율 b 조정이 간단한 방법 |
| Understanding Diffusion Objectives as the ELBO (Kingma & Gao, arXiv:2303.00848) | 여러 확산 손실 가중을 하나로 묶음 | `../sd3_rectified_flow/` `02`, `03` §1.2에서 EDM 가중의 상수 배를 정리 |
| Rethinking FID (Jayasumana 외, arXiv:2401.09603) | EDM의 평가 지표 FID에 대한 반론 | 초록: 정규성 가정과 표본 복잡도 문제, 사람 평가와 어긋남, 표본 수에 따라 결과가 달라짐. 같은 체크포인트의 반복 변동 표는 없음(본문 확인, 2027-01-02). 반복 변동의 실측은 Chong & Forsyth(arXiv:1911.07023) 표 1(`03` §7.4) |

- 이 저장소에서 원문으로 읽은 것은 EDM과 EDM2(2027-01-02)이고, 위 표의 나머지는 arXiv API 초록으로만 확인했습니다. 본문 주장으로 인용하려면 해당 논문을 직접 읽어야 합니다.

## 4. 이 저장소와 이웃 저장소의 분석과의 관계

| 분석 | 관계 |
|---|---|
| `../ddpm/`, `../ddim/`, `../score_sde/` | EDM 표 1의 VP, DDIM, VE 열의 바탕. `../ddim/` `03`도 닫힌 식 잡음 예측기로 검산했고 EDM은 그 틀을 σ-축으로 일반화합니다. DDIM의 x̄ 스텝이 σ-축 오일러 스텝임은 이 폴더 `03` §1.6에서 다시 확인했습니다 |
| `../classifier_free_guidance/` | 가이던스와 표집기의 결합. autoguidance는 EDM2 위에서 동작 |
| `../sd3_rectified_flow/` | 손실 가중과 시간 표본 비교. 표 1에서 edm(−1.2, 1.2)가 최하위 군(FID 15.58)이었다는 기록이 있고, EDM의 가중이 다른 정식화와 상수 8배 차이임을 도출해 두었습니다(`03` §1.2). 이 폴더 `03` §2의 "손실 여유" 곡선이 그 분포의 위치를 닫힌 식으로 보여 줍니다 |
| `../stochastic_interpolants/` | 헌 SDE 적분기를 빌려 씀(§6.2) |
| `../meanflow/` | diffusion, score, PF-ODE의 바탕으로 EDM을 인용 |
| `../consistency_models/`(있으면) | EDM 꼴 매개화와 경계 조건, 헌 교사 |
| `../progressive_distillation/` | EDM이 스킵 연결 매개화의 선행으로 인용([44]) |


## 5. 자료 표

| 자료 | 내용 | 라이선스 | 크기·별·마지막 push | 확인 |
|---|---|---|---|---|
| arXiv:2206.00364 | 논문 v2(2022-10-11, 19 MB, 본문 12쪽 + 부록) | arXiv 비독점 배포 라이선스(CC가 아님) | v1 2022-06-01, v2 2022-10-11 | PDF를 받아 `pdftotext`로 변환. v1도 받아 표 2와 초록을 대조 |
| github.com/NVlabs/edm | 저자 공식 PyTorch 구현, 사전학습 모델 링크 | CC BY-NC-SA 4.0(`LICENSE.txt`, GitHub API는 NOASSERTION) | clone 4.6 MB, 별 2,019, 포크 216, 마지막 push 2024-03-16 | `repo/`에 얕은 clone, 커밋 `008a4e5`, 정적으로만 읽음 |
| github.com/NVlabs/edm2 | 후속 EDM2 구현 | 확인 안 함(API는 NOASSERTION) | 별 856, 마지막 push 2024-12-09 | 정적으로 읽음(커밋 `4bf8162`, `training/networks_edm2.py`, `training_loop.py`), 실행 안 함 |
| NeurIPS 2022 proceedings | `papers.nips.cc/paper_files/paper/2022/hash/a98846e9d9cc01cfb87eb694d946ce6b-Abstract-Conference.html` | — | 공개일 2022-12-06 | 페이지 메타데이터 확인 |
