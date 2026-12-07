# 04. 논문 ↔ 공개 코드 대조(D1–D14)와 주장 판정(C1–C12)

**코드는 실행하지 않고 정적으로만 읽었습니다.** vLLM 포크는 `gh api`로 `scripts/`의 파일 다섯 개(`run-l3-8b.sh`, `bench_latency.py`, `common.py`, `vis_speedup.py`, `run-l3-8b-quick.sh`)만 받았고, 시뮬레이터는 `repo/simulator/`에 얕게 clone했습니다(HEAD `2fdccbd`). 포크 분석 브랜치 `perf/e2e-v0.10.1.1`의 HEAD는 `f967d11`이고 **마지막 push가 2026-08-03이라 논문 측정 시점의 코드와 같다는 보장이 없습니다**(논문 v2 2026-03, proceedings 2026-04).

## 1. 논문 ↔ 코드 대조

| # | 논문 | 코드 | 판정 | 영향 |
|---|---|---|---|---|
| D1 | "vLLM v0.10.1.1" | 포크는 vLLM 전체(98.5 MB). 측정 하네스는 `scripts/`의 `bench_latency.py`, `run-*.sh`, `vis_speedup.py` | 일치 | 수정한 vLLM 부분은 읽지 않음(초안 모델 지원은 Tomas Ruiz 구현) |
| D2 | §3.1(proceedings): "각 요청을 복제해 배치 크기를 맞춘다. steady-load" | `prompts = [input_request.prompt] * batch_size` 후 `llm.generate(prompts, ...)` 한 번(동기 오프라인 호출), 프롬프트 500개를 순서대로 | **일치, 의미가 큼** | 배치는 **같은 프롬프트 B개**. 요청 간 이질성, 도착 과정, 꼬리 지연 없음. temperature 0이라 복제본이 거의 같은 출력(Table 1이 보인 작은 변동만 다름). 서빙의 "배치 크기 B"가 아니라 "B개 복제를 한 번에" |
| D3 | "속도 향상 = SD 처리량 / 기준선 처리량" | `compute_throughput`: **요청마다 sum(출력 길이)/duration을 구해 평균**, speedup = tpt[SD][bs] / tpt[none][bs](평균의 비). duration에는 prefill 포함 | 논문은 집계 방식을 적지 않음 | 같은 시간 모형에서 요청별 평균 대 합산이 bs=1 InstructCoder 2.03 대 1.85(`03` §2, §7). 칸마다 다름(다른 데이터셋 ±1%) |
| D4 | "temperature 0, 최대 8K" | `vis_speedup.load_method_data`: **`finished_reason != "stop"`인 요청은 버리고** 방법·배치마다 최대 500개만 사용. 요청 키는 `hash(prompt)`. 기준선과 SD가 **같은 프롬프트 집합이라는 보장은 코드에 없음**(요청 수가 500 미만일 때 경고만 출력) | 논문은 필터를 적지 않음 | 8192 토큰에 닿은 요청(긴 출력)이 빠짐. Fig. 7의 BLEU 구간 요청 합이 495(500 아님)인 것과 일치하는 현상. SD와 기준선의 비결정성 때문에 서로 다른 요청이 빠지면 비짝 비교 |
| D5 | "KV 캐시 관리, 연속 배칭, chunked prefill, CUDA 그래프를 포함한 **모든 기본 최적화를 켰다**" | `LLM(..., enable_prefix_caching=False, enforce_eager=False, dtype="bfloat16", seed=42)`. `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `VLLM_USE_V1=1` | **prefix caching을 끔** | 같은 프롬프트 복제에서 prefix caching을 켰다면 prefill이 공유됨. 방향은 SD와 기준선 모두에 영향. 문장과 코드가 다름 |
| D6 | "엔진 오버헤드 3–12%"(§5.1) | 위 환경변수가 **엔진 코어를 같은 프로세스에서 실행**(V1 멀티프로세싱 끔) | 설정 의존 | 서빙 배포(API 서버 + 별도 엔진 프로세스, 비동기 스케줄링)와 오버헤드 구성이 다를 수 있음 |
| D7 | EAGLE-3: k=3, 초안 모델 k=3, n-gram lookup 3–7, k=3·5 | `speculative_config` 조립(`method`, `num_speculative_tokens`, `prompt_lookup_max=7`, `min=3`; 초안 모델은 `disable_padded_drafter_batch=True`) | 일치 | 초안 모델만 padded drafter batch를 끔(다른 방법과 설정이 다름). 효과 크기 미상 |
| D8 | 요청 500개 평균, 오차 막대 없음 | `num_reqs=500`, 요청마다 `llm.generate` 1회. 반복 실행 인자 없음. `--batch_sizes "1 16 64 128"`(`run-l3-8b.sh`) | 일치 | **같은 구성의 반복이 없다**. Fig. 1의 점은 4개 배치 크기에서만(bs=8, 32는 Fig. 8·17 시뮬레이터에만) |
| D9 | §8: 시뮬레이터가 "실제 벤치마크 데이터에 근거" | `predictor.py`: 목표 `5.886 ms + 21.0 µs × 토큰 + 39.3 ns × KV`, 초안(EAGLE) `2.135 ms + 0.84 µs × 입력 길이 + 2.4 ns × KV`, n-gram 초안 = 검증의 0.5875%, 단계 오버헤드 1.207 ms. 주석: "fitted with instructcoder bs=1,8,16,32,64" | 일치하나 **적합 범위가 InstructCoder, bs ≤ 64** | 나머지 3개 데이터셋과 bs=128은 외삽. 우리 재현으로 Fig. 1 측정 대비 −6–−12%(`03` §6.1). 계수는 `03` §4.1에서 H100 SXM roofline과 물리적으로 일치 |
| D10 | n-gram 고정 길이 시뮬레이션 | `NGRAM_MATCHING_PROBABILITY = {sharegpt: 0.2, cnn: 0.4, gsm8k: 0.2, instructcoder: 0.8}`를 **손으로 정한 상수로 두고 난수로** 매칭 여부 결정(`random.seed(42)`). 주석 "not very accurate" | 논문에 언급 없음 | 고정 길이 n-gram 곡선(Fig. 8, 17 (a))은 이 상수에 의존. 우리는 재현에서 제외 |
| D11 | §8.2 Oracle Combine "EAGLE 또는 n-gram 중 더 긴 쪽 선택" | `get_propose_method`: COMBINE 모드는 `Unknown Ground Truth ... always use NGRAM` 경고 후 **n-gram 시간 모형**(검증의 0.5875%)을 씀. `combined_switching_overhead = 0.0` | **EAGLE 초안 비용이 빠짐** | v2 Fig. 12의 4.9×는 이 모형의 값(우리 재현 4.893). proceedings Fig. 10의 별은 EAGLE 비용을 반영한 값과 0.1–0.6% 일치(`03` §6.3). 공개 코드로는 고친 값도, 음영(전환 오버헤드)도 만들 수 없음 |
| D12 | 오라클은 제안 길이를 g−1로 정함 | `predict_draft_time`: EAGLE 초안은 제안 토큰 수에 거의 무관(0.84 µs/토큰). g=1인 단계에도 고정 2.135 ms 부과 | 가정 | 긴 제안에 낙관적이고 g=1에는 비관적. 비례 가격으로 바꾸면 EAGLE3 오라클이 bs=1에서 +1–10%(`03` §6.2) |
| D13 | Fig. 9–10 등에서 "EAGLE3"(proceedings), v2에서는 "EAGLE" | 시뮬레이터 인자 `--proposer eagle3`가 `AccLenGroundTruth.EAGLE`, 데이터 키 `acc_eagle`을 읽음. 파일에 `acc_eagle_three` 키는 없음 | 이름 혼선 | 데이터의 평균 g가 Table 4의 EAGLE-3 열에 가까워 EAGLE-3의 트레이스로 보임(`03` §3). v2의 "EAGLE" 라벨은 부정확했을 가능성 |
| D14 | 부록 B: 8B 전체 실행 24–36시간(1×H100), 시뮬레이터 30–40분 | `run-l3-8b.sh`: 4 데이터셋 × 4 방법 × 4 배치 × 500요청. `simulate_and_plot.sh` | 일치 | 우리는 둘 다 실행하지 않음. 시뮬레이터는 이 맥 규모(2분)를 넘어 R로 제안 |

## 2. 주장 판정

판정 척도: **재현**(우리 재계산이 일치), **방향 일치**(부호·순서는 같고 크기는 다름), **부분**(일부만), **불일치**, **미검증**(자료 없음).

| # | 주장(위치) | 우리 검증 | 판정 |
|---|---|---|---|
| C1 | 속도 향상은 배치 크기와 함께 줄고 큰 모델일수록 크게 줄어든다(§3.2, Fig. 1) | 39/39 단조 감소, 평균 1.77 → 1.17, 유지 몫 8B 0.34 대 70B 0.14(`03` §1) | **재현** |
| C2 | GSM8K EAGLE 1.73× → 1.21×(§3.2) | 1.731 → 1.214(그림 점) | **재현** |
| C3 | "ShareGPT, EAGLE, bs 1 → 32: 8B 4.3%, 70B 14.0% 감소"(§3.2) | 8B 4.2%(반올림 안), 70B 12.2%(반올림 범위 11.8–12.7%), 그림에 bs=32 없음 | **부분**(14.0% 불일치) |
| C4 | "모든 SD 변형이 모든 워크로드에서 기준선보다 낫다"(§1) | bs=128에서 3칸이 1× 미만(Qwen3-8B n-gram-3 GSM8K 0.994, 초안 모델 CNN 0.970, ShareGPT 0.912) | **불일치**(§3.2의 "most"는 맞음) |
| C5 | "70B는 4장이라 이미 연산 한계"(§3.2) | ridge는 TP와 무관(280). 유지 몫 모형 0.596(통신 포함 0.567) 대 측정 0.52는 KV 완충·초안 비용 비·통신으로 설명되나 TP 자체는 아님(`03` §4.2) | **불일치**(현상은 맞고 설명이 틀림) |
| C6 | 식 (1)은 속도 향상을 설명한다(§4.1) | bs=1에서 EAGLE-3 측정과 3개 데이터셋 ±3%, InstructCoder는 집계 방식 차이(`03` §2). 위치별 조건부 수락이 거의 일정해 i.i.d. 가정 성립 | **재현**(bs=1, k=3), 큰 배치는 가정 밖(각주 4) |
| C7 | 검증이 시간의 42–95%(§5.1) | Fig. 3 수치는 읽지 않음. 모형은 검증 시간이 bs와 함께 커지는 방향과 일치 | **미검증**(방향 일치) |
| C8 | 메모리 오버헤드 최소(Table 2) | 18칸 모두 재계산 일치, KV 오버헤드 EAGLE +3%, 초안 모델 Qwen3-0.6B +78%(`03` §8) | **재현** |
| C9 | n-gram은 BLEU > 0.6에서 모든 배치에서 EAGLE을 이긴다(최대 +53%/+100%)(§7) | 8B·Qwen 성립, **70B 불성립**, 최대값 근거 구간 **요청 4개**(`03` §5) | **부분** |
| C10 | 트리 검증은 bs=1에서만 이득, k=21은 bs=64에서 1× 미만(§3.2, 부록 Fig. 13) | 점 값 확인(Qwen3-8B GSM8K 1.848 → 0.584), roofline 교차 38 대 보간 37 | **재현** |
| C11 | 오라클 상한(§8.1)과 격차는 배치와 함께 벌어진다 | 시뮬레이터 재현 120점 0.2%. 상대 격차 8/8, 절대 격차 6/8에서 벌어짐 | **재현**(상대 기준) |
| C12 | Oracle Combine 최대 4.9×(§1) | 공개 코드 모형에서 4.893(재현). EAGLE 비용 반영 4.333이고 proceedings Fig. 10은 4.337. §1의 4.9×는 **같은 논문의 Fig. 10과 불일치** | **부분**(§1의 수치만 낡음) |

## 3. 인용할 때 붙일 단서가 되는 한 줄 요약

1. 속도 향상은 **같은 프롬프트 B개 복제를 한 번에 호출한 오프라인 측정**의 처리량 비이고, 요청별 처리량의 평균 대 평균이며 반복이 없습니다(D2, D3, D8).
2. "프로덕션 엔진"이지만 **prefix caching은 꺼져 있고** 출력이 8K에 닿은 요청은 제외됩니다(D4, D5).
3. 오라클 상한은 시뮬레이터 모형(InstructCoder bs ≤ 64에 적합)과 "한 방법의 길이만 안다"는 가정 아래의 값입니다(D9, D12).
4. Oracle Combine은 **4.9×(§1, 공개 코드)와 약 4.3×(Fig. 10, EAGLE 비용 반영)**가 한 논문에 공존합니다(D11).
