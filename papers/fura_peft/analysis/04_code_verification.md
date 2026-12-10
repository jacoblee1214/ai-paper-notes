# FuRA 04. 논문 대 공식 코드 대조 (정적)

공식 저장소 `github.com/yequanzhao/FuRA` 커밋 `9c68151f3cf8`(2026-10-15)을 `repo/`에 얕게 clone해 **읽기만** 했습니다(실행, 설치, 가중치·데이터 다운로드 없음). 확인한 파일: `fura/btt_layer.py`, `fura/triton_blocktt.py`, `commonsense/src/finetune_blocktt.py`, `commonsense/bash_scripts/*.sh`, `commonsense/reproduce.sh`, `rl/reproduce.sh`, `rl/run_rl.py`(인자 기본값), `rl/run_rl_7B.sh`, `README.md`. 논문 판은 v2입니다.

## 1. 코드가 논문과 맞는 곳

- BTT 분해: 블록 SVD(`torch.linalg.svd(full_matrices=False)`)로 U, S, Vh를 얻고 `btt_l = U`(고정), `btt_r = Vh`(학습), `btt_s = S`(`keep_trainable`이면 학습)로 둔다(`BTTLayer.init_from_linear_weight`). `rank="full"`은 `min(a, b)`이다. 논문 식 4와 알고리즘 1과 같다.
- 학습 수: `btt_r`는 `(n, b, m·r)`, `btt_s`는 `(m, n, r)`라 `n·b·r + n·r`이고 m = 1, r = b에서 d_in·(b + 1)이다(논문 부록 D.5 식).
- 합치기: `materialize_dense_weight`가 `l * s`와 `r`의 einsum으로 밀집 W'를 만든다(논문 "병합해 추론 비용 없음").
- 하이퍼파라미터: 상식 SFT는 AdamW, 학습률 2e-4(LLaMA-3-8B), 배치 8 x 누적 2, 3 에폭, 선형 스케줄, 워밍업 0.03, bf16, 그래디언트 체크포인팅, 7모듈(`trainable_type=all`)로 표 9와 같다. LoRA 스크립트는 r = 64, alpha = 128, 모듈 q, k, v, up, down(5개)이 기본이라 부록 D.2의 서술과 같다. `--load_last_model`로 마지막 체크포인트를 쓴다(최고 검증 체크포인트 선택 없음).
- RL: GRPO 50 스텝, 프롬프트 32, 그룹 8, 에폭 1이 `run_rl.py` 기본값이다(표 10과 같다).
- 베이스라인 코드: `finetune_lora.py`가 lora, dora, pissa(`pissa_niter_4`), milora, randlora를 지원한다. PiSSA는 빠른 SVD 초기화(niter = 4)라 정확한 SVD와 다르다.

## 2. 차이 D1–D9

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 부록 D.6: 기본 형상은 Q/K/V/O가 머리 정렬 (n = 32, b = 128), gate·up (64, 64), down (112, 128) | `convert_linear_to_btt`는 `factorize_by_head=True`(기본)여도 입력 분해를 직접 정하지 않으면 **o_proj만 (32, 128)**, q·k·v는 `_closest_factor_pair`로 (64, 64). gate·up (64, 64), down (112, 128) | 표 1·3의 1.46%(LLaMA-2는 1.53%)는 **코드 기본 형상으로 재현**되고 글의 형상이면 1.76%(`03` §2.1). 표 20의 "기본" 행은 1.46%이므로 글 쪽이 틀린 서술이다 |
| D2 | 부록 B.2: S는 작은 활성값에 곱한다(Z~ = diag(S) Z) | 기본 `forward`(`BTTLayer.forward`, 토치 경로)는 `btt_l * btt_s`로 **스케일된 큰 코어를 밀집으로 만든 뒤** bmm | 순전파 FLOPs는 같지만 역전파에서 autograd가 스케일된 L의 밀집 wgrad를 계산한다. 센 값은 Full FT와 같은 FLOPs(`03` §2.3). 측정하지 않음 |
| D3 | 표 1: FuRA 0.046 s/step, 메모리 22.7 GB(LoRA와 같은 수준). 측정 경로 미기재 | 상식 SFT 스크립트의 `convert_linear_to_btt` 호출에 `forward_impl` 인자가 없어 **토치 경로**(D2). 효율 경로는 (a) `triton_blocktt.py`(`forward_impl="triton"`, RL 트랙에서만 기본 `--blocktt-forward-impl triton`)이고 (b) 환경변수 `FURA_FUSED_STEP2=1`로 켜는 `fura_kernels`는 **저장소에 없다**. Triton 커널 파일 첫 줄이 "스케일된 큰 코어를 만들지 않고 작은 활성값을 스케일한다"고 밝히고 커밋 시점이 2026-10-06(v2 직전) | 표 1의 시간·메모리가 어떤 경로의 측정인지 코드만으로는 알 수 없다. 공개 상식 스크립트를 그대로 돌리면 0.046 s에 못 미칠 수 있다. 확인하려면 GPU 프로파일이 필요하다 |
| D4 | 표 10: FuRA RL 학습률 1e-4(Qwen3-1.7B, Qwen2.5-7B 모두). 그림 5b 범례: Qwen2.5-7B FuRA lr 3e-5 | `rl/reproduce.sh` FuRA 기본 학습률 **9e-5**(LoRA와 SVD도 9e-5, Full FT 1e-5) | 세 곳이 서로 다르다. 어느 값이 표 4의 실행인지 알 수 없다 |
| D5 | 표 4: LoRA, DoRA, PiSSA, MiLoRA, RandLoRA 기준선의 학습률·랭크가 본문과 부록 어디에도 없음(§6 "원 논문의 최적 설정") | `rl/reproduce.sh`에서 LoRA는 **r = 32**, 학습률 9e-5. 상식 `reproduce.sh` 주석도 "LoRA r = 32"인데 같은 폴더 `finetune_commonsense_lora.sh` 기본은 r = 64 | RL 기준선의 예산을 확인할 수 없다. LoRA r = 32는 FuRA(1.46%)보다 작은 예산이다 |
| D6 | 표 3: FuRA는 시드 42, 43, 44의 평균 | 스크립트 기본 시드 43 하나. 시드 스윕은 `seed` 환경변수로 직접 | `reproduce.sh`를 그대로 돌리면 단일 시드값(87.91)이 나오고 표 3의 88.01(3시드 평균)과 다르다(표 14) |
| D7 | 부록 D.5: LLaVA 1.37% 유도에서 입력 4096인 6개 모듈이 모두 (64, 64) | 기본 코드 형상은 o_proj (32, 128)(D1). LLaVA 트랙은 별도 `vlm/` 코드(`train_btt.py`)라 이 대조에서 확인하지 못함 | o_proj를 코드 기본 (32, 128)로 놓으면 같은 식에서 104.95M = 1.49%(7.06B 분모)다. `vlm/` 트랙의 실제 형상은 확인 못 함 |
| D8 | 초록·본문: QFuRA 구현(NF4 L, bf16 R·S) | `qfura_commonsense/src/finetune_qfura.py`가 있다. 보정 BTT 경로(`calib_mode != none`)는 선택 의존 `compress` 라이브러리가 없으면 오류 | 논문 QFuRA에 보정이 필요한지는 불명. 공개 스크립트는 `calib_mode none` 기본 |
| D9 | README: 라이선스 Apache-2.0, 커널 설계 문서 `docs/kernel.md` 안내 | 루트 `LICENSE` 파일 없음(GitHub 라이선스 null), `docs/` 폴더 없음 | 재사용 조건이 불분명. 문서 링크 끊김 |

- D1과 D3은 서로 얽혀 있습니다. 파라미터 비율(D1)은 공식 코드로 재현되므로 표 1·3의 "1.46%"는 믿을 수 있고, 시간·메모리(D3)가 어느 구현의 값인지가 불명입니다.
- README 요약의 "LoRA 기준선 rank 32"(D5)와 "Qwen3-7B 구성"(README는 Qwen3-7B, 코드와 논문은 Qwen2.5-7B)은 문서 오기로 보입니다.

## 3. 주장 검증 요약 C1–C10

| # | 주장 | 결과 | 근거 |
|---|---|---|---|
| C1 | 식 5, 표 2의 유효 갱신 | 일치(SGD 한 걸음) | `03` §1.1 |
| C2 | "한 기저 고정 = 사전학습 열 공간 제약" | 직사각 블록에서만. 정방 SVD FT는 전처리만 | `03` §1.2 |
| C3 | AdamW에서도 S² 전처리 | 부호 극한에서 S¹. 해석은 SGD에만 정확 | `03` §1.3 |
| C4 | 전체 랭크 용량(Claim 1) | 일치. 표현력은 블록별 부분공간에 갇힘 | `03` §1.4 |
| C5 | 파라미터 1.46% LoRA 수준 | 코드 기본 형상으로 재현 | `03` §2.1, D1 |
| C6 | 스텝 시간·메모리 LoRA 수준 | 미확인. 경로·활성값 계수에서 설명 불충분 | `03` §2.3, D2, D3 |
| C7 | LLaMA-3-8B 상식 +1.37 over Full FT | 시험 표본 오차 기준 z = 3.1. 기준선 단일 실행, LIFT와 구분 불가 | `03` §4.1 |
| C8 | 수학 RL에서 Full FT 이상 | 구간이 0 포함(8칸 중 7칸), Holm 후 0개 | `03` §4.2 |
| C9 | SVD FT > Full FT (같은 파라미터 수) | 목표 영역 표본 오차 안. 원천 영역은 단일 실행·학습률 1개 | `03` §4.4 |
| C10 | LLaVA에서 DoRA와 같다(67.6) | 재계산 67.47. DoRA에 -0.23 | `03` §3.1, §4.5 |
