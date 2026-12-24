# 04. 코드 대조: 논문 대 공식 저장소

대상: `github.com/iie-ycx/RLSD` 커밋 `aca313b978de4fb3a509ddf1831bf61fe597a2eb`(2026-05-19, 2.6 MB, `repo/`에 얕게 clone). **정적으로만 읽었고 실행·설치는 하지 않았습니다.** 라이선스: GitHub 필드 없음, `LICENSE` 파일 없음, README가 "EasyR1과 같은 라이선스"(Apache-2.0)라고만 씀. 핵심 파일: `verl/workers/actor/dp_opsd_actor.py`(`_build_stgca_advantages`, `update_policy_grpo_opsd`), `verl/trainer/opsd_trainer.py`(`RaySimpleGRPOOPSDTrainer`), `verl/trainer/opsd_config.py`, `examples/visual_rl/*`.

코드의 옛 이름은 `stgca_*`이고 `rlsd_*`는 별칭입니다(`opsd_config.py` 296–310행).

## 공식 자료에 없는 것

- **평가 코드와 벤치마크별 결과 파일이 없습니다.** README의 성능 표는 논문 표 2를 그대로 옮긴 것입니다. 표 2는 외부에서 문항 단위로 다시 계산할 수 없습니다.
- 체크포인트 없음. HF 자료 `iieycx/rlsd-train-MMFineReason-123K`는 학습·검증용이고 12.2 GB(받지 않음)입니다. 파일 목록: `MMFineReason_data_with_conclusion.json`, `MMFineReason_images.zip`, `val_data_image.zip`, `vl_math_val_mini_data.json`.

## 일치하는 것

| 항목 | 논문 | 코드 |
|---|---|---|
| 증거 가중치 | w_t = exp(sign(A)·(log P_T − log P_S)) (식 14) | `weights = exp(sign_adv * delta)`, `delta = (teacher_lp − student_lp).detach()` |
| 클립과 보간 | Â = A·((1−λ)+λ·clip(w, 1−ε_w, 1+ε_w)) (알고리즘 1 줄 17) | `reweight = (1−lam) + lam·clamp(weights, 1−clip_range, 1+clip_range)`, `advantages * reweight.detach()` |
| 이점 | 그룹 상대 이점(식 1) | `algorithm.adv_estimator=grpo` 강제(`RaySimpleGRPOOPSDTrainer`) |
| 정답만 특권 정보 | §5.1 | 스크립트가 `data.trajectory_key=answer`를 지정, 교사 템플릿에 정답 문자열을 "reference solution"으로 제시 |
| 그 외 하이퍼 | lr 1e-6, 배치 256, 롤아웃 8, ε 0.2/0.28, KL·엔트로피 항 없음 | `rlsd_train.sh`, `rlsd_config.yaml` (대부분 일치) |

## 차이 D1–D10

**D1. 식 16은 코드에 없습니다.** 코드는 식 15(+λ 보간)로 이점을 만들고 표준 PPO/GRPO 손실(`compute_policy_loss`)에 넣습니다. 식 16의 min(w_t A, clip(w_t)A) 형태는 어디에도 구현되지 않았습니다(`03` §4).

**D2. λ 감쇠: 논문 50스텝, 스크립트 60스텝, yaml에는 없음.** 논문 §5.1은 "λ를 0.5에서 처음 50스텝 동안 0으로 선형 감쇠"입니다. `rlsd_train.sh`는 `rlsd_lambda_decay_steps=60`을 CLI로 주입합니다. `rlsd_config.yaml`의 `opsd:` 절에는 감쇠 항목이 없고 기본값 `rlsd_lambda_decay_steps: 0`은 "감쇠 없음"(λ=0.5 유지)입니다. 스크립트 없이 yaml만 쓰면 감쇠하지 않는 RLSD가 됩니다. 어느 쪽이 그림 5의 실행인지 논문에 없습니다(`03` §4).

**D3. 교사 동기화 주기: 논문 10스텝, 스크립트 20스텝, yaml 기본 0(영구 동결).** `rlsd_teacher_sync_interval` 기본값이 0이고 yaml은 `freeze_teacher_model: true`이므로 스크립트 없이는 교사가 초기 체크포인트에 고정됩니다.
- 영향: 코드의 Δ_t = log P_T^{동결 교사}(y_t \| x, r) − log P_S^{현재 학생}(y_t \| x)입니다. 논문 식 13은 "같은 모델이라 Δ_t가 r의 기여만 분리한다"고 하는데, 동기화 직후가 아니면 **학생의 최근 학습 이동(drift)이 Δ_t에 섞입니다.** 논문 A.4의 "공유 파라미터" 논의와 이 구현은 다릅니다.

**D4. 교사 맥락의 기본값은 정답이 아니라 235B 교사의 풀이 흔적.** `rlsd_config.yaml`의 `trajectory_key: qwen3vl_235b_thinking_response`와 `_get_self_distill_hints`("trajectory가 있으면 그것, 없을 때만 정답")에 따라 yaml만 쓰면 교사가 **큰 모델의 풀이 전체**를 봅니다. 스크립트만 `data.trajectory_key=answer`로 덮어씁니다. 논문이 강조하는 "정답만 필요"는 스크립트 경로에서만 성립합니다. 같은 데이터 필드가 OPSD 기준선에서는 풀이 흔적으로 쓰입니다.

**D5. 논문에 없는 옵션과 그 이유 서술.** 코드에는 기본값 꺼짐으로 `rlsd_thought_only`(추론 구간 토큰에만 재가중), `rlsd_negative_only`(오답 궤적에만 재가중), `rlsd_lambda_warmup_steps`가 있습니다. `opsd_config.py`의 설명은 `negative_only`가 "**정답 응답의 추론 토큰을 덜 강화해서 생기는 응답 길이 붕괴를 피한다**"이고, warmup은 "RLSD 전에 순수 GRPO로 형식을 먼저 배우게 한다"입니다. 논문은 길이 붕괴와 형식 학습 문제를 보고하지 않으며 어떤 설정이 표 2의 값을 냈는지 쓰지 않습니다. 이 옵션들을 탐색한 과정이 있었다면 표 2의 RLSD 설정이 사후 선택일 수 있습니다(확인 불가, 가정이 아니라 가능성).

**D6. 롤아웃 수.** 논문 8. `rlsd_config.yaml` 4, `grpo_baseline_config.yaml` 8, 스크립트는 둘 다 8(`ROLLOUT_N` 기본). 스크립트 경로에서는 일치.

**D7. 프롬프트·응답 길이.** 논문 §5.1은 prompt 4096, response 4096, 컨텍스트 8192. 스크립트는 response를 4096으로 지정하지만 `max_prompt_length`는 yaml의 **16384**(두 설정 모두 동일)이고 교사 입력 상한은 `opsd.max_trajectory_length=12000`입니다. 논문과 숫자가 다릅니다. 학습에서 프롬프트 잘림이 있었는지는 알 수 없습니다.

**D8. 기준선과 RLSD의 진입점이 다릅니다.** GRPO 기준선은 `verl.trainer.main`, RLSD는 `verl.trainer.opsd_main`(`RaySimpleGRPOOPSDTrainer`)입니다. yaml 비교에서 RLSD 쪽 `online_filtering`, `filter_*` 항목이 없고 GRPO 쪽에는 `online_filtering: false`가 있어 값이 같게 취급될 가능성이 높지만, 두 트레이너가 동일한 이점·손실·배치 구성을 쓰는지는 정적 읽기로 확인하지 못했습니다(트레이너 5,369줄 중 이 경로만 읽음).

**D9. 검증 설정.** 공개 yaml은 매 5스텝 검증(`val_freq: 5`)과 샘플링(T 0.7, top-p 0.8, top-k 20, presence 1.5, n=1)입니다. 표 2의 벤치마크 평가가 같은 설정인지는 평가 코드가 없어 확인할 수 없습니다(`03` §3.2의 격자 밖 칸).

**D10. 정리 5의 가정 vs 구현.** "교사와 학생이 같은 모델"(식 5)이지만 D3의 동결 교사 때문에 P_T는 과거 스냅샷입니다. 정리 5(iii)의 "PS→PT면 w→1"이 구현에서는 교사 갱신 시점에만 맞습니다.

## 계산량 관련 (코드로 확인)

- 교사 순전파는 갱신 단계에서 **미니배치마다 `torch.no_grad()`로 한 번 더** 돕니다(`update_policy_grpo_opsd`). 롤아웃 단계의 생성은 늘지 않습니다. 동결 교사는 actor와 별도 `teacher_module`로 보관되고(동기화 시 파라미터를 복사, `_sync_teacher_from_actor`) 가중치 사본이 하나 더 필요합니다. 논문의 "추가 모델 없음"은 외부 교사가 없다는 뜻이며 사본 하나는 듭니다(적재 위치와 오프로드는 확인하지 않음).
- 응답당 교사 맥락 구성 비용(토큰화, 이미지 처리)도 따로 듭니다.

## 인용 쓰임

- "RLSD는 알고리즘 1과 코드가 일치한다": 식 13–15와 알고리즘 1 줄 17은 일치, **식 16과 λ 일정·교사 동기화·교사 맥락은 일치하지 않는다**.
- 코드는 학습만 재현 가능하게 하고 표 2의 수치는 재현 불가(평가 코드·결과 파일·체크포인트 없음).
