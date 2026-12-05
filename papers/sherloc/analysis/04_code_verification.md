# 04. 논문 대 공식 코드 (정적 대조)

대상: `NVIDIA-NeMo/Skills`의 `recipes/sherloc/`(Apache-2.0). 모노레포 전체가 약 400 MB라 `git clone --depth 1 --filter=blob:none --sparse` 후 `recipes/sherloc/`(536 KB)만 받았습니다. 읽은 커밋은 `b123c1ac994f105a0624c099725229bfd1fd19d8`(2026-12-03)이고, 레시피 추가 커밋은 `cb54e911`(2026-08-27, PR #1520)입니다. **코드는 실행하지 않았고 설치도 하지 않았습니다**(단위 테스트 `tests/`도 실행하지 않았습니다).

## 1. 구조 대조 (일치)

| 항목 | 논문 | 코드 | 결과 |
|---|---|---|---|
| 도구 4개 | View File, Codebase Search, Repository Tree, Connected Tree(§3.2) | `view_file`, `codebase_search`, `repo_tree`, `connected_tree`(`prompt/eval/sherloc/system.yaml`, `tool_executor.py`) | 일치 |
| 상호작용 상한 | 최대 20턴(§3.3) | `total_steps: int = 20`(`inference/sherloc.py`) | 일치 |
| 샘플링 | 온도 0.99, top-p 0.95, top-k 비활성, 호출당 81,920 토큰(재현성 절) | `temperature=0.99, top_k=0, top_p=0.95, tokens_to_generate=81920` | 일치 |
| 자기 복구 5가지 | 문맥 관리, 루프 감지, 암묵 도구 호출 복구, 응답 길이 관리, 마지막 턴 프롬프트(§3.4) | `enable_enhanced_context`, `enable_loop_detection`(임계 3), `enable_implicit_tool_detection`, `enable_response_length_management`, `enable_final_turn_prompt`, 모두 기본 True. 마지막 턴 프롬프트는 마지막 허용 단계에서만 발동(`should_inject_final_turn`) | 일치 |
| 출력 형식 | `<findings>`와 `<locations>`, 5필드 | 시스템 프롬프트가 5개 글머리표(위치 설명, 근본 원인, 해결 아이디어, 의존성, 테스트 영향)를 요구하고 `path:L<start>-L<end>`를 파싱 | 일치(D2 참조) |
| 첫 응답은 도구 호출 | §3.3, 부록 H | 프롬프트로만 요구하고 코드는 강제하지 않음. 논문도 R1의 10% 무도구 답을 보고(§4.4) | 일치 |
| 정답 패치 비노출 | 암묵적 | `inference/sherloc.py`에서 정답 패치는 "정답이 저장소에 남았는지 비율" 계산에만 쓰고 프롬프트에 넣지 않는다고 주석과 코드가 일치(패치가 프롬프트 문자열 구성에 쓰이지 않음을 확인) | 일치 |
| Python 한정 | Limitations | 기본 확장자 `py`, `cfg`, 임포트 그래프도 파이썬 | 일치 |

## 2. 차이 (D1–D8)

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| **D1** | §4.1: accuracy@1은 "상위 1개 예측 파일이 정답 파일인 문항 비율", recall@1은 "상위 1개 예측이 되찾은 정답 파일 비율" | `evaluation/sherloc.py`의 `file_recall = |정답 파일 ∩ 예측 파일 집합| / |정답 파일|`이고 예측 파일은 `<locations>`의 모든 파일입니다. "@1"은 생성 1회(pass@1)를 뜻한다고 `metrics/sherloc.py`가 설명합니다. 프롬프트는 "모든 수정 위치를 내라"고 요구합니다 | **높음.** 상위 1개 기준이 아니라 집합 기준이라 Lite 84.33%는 상위 1개 정확도의 상한이고, 정확 일치 78.08%가 하한입니다(`03` §5). 순위형 비교 대상(SWERank 83.21%)과 같은 지표가 아닐 수 있습니다 |
| D2 | "구조화된 진단 소견", 5필드(초록, §3.3) | 코드는 `<findings>` 블록 텍스트를 문자열 그대로 저장하고 모델이 생략하면 `null`입니다(`dialog_processor.extract_findings`). README도 "free-form diagnosis"라 부릅니다. 5필드의 존재·순서를 검증하지 않습니다 | 중간. "구조화"는 프롬프트가 요구한 글머리표 형식이고 강제된 스키마가 아닙니다. 하류 주입 실험의 소견은 이 문자열을 필드로 쪼갠 것(표 9)인데 쪼개는 코드는 공개되지 않았습니다 |
| D3 | §3.1: 문서, 빌드 산출물, 의존성, 버전 관리 폴더를 뺀 저장소 트리 | `DEFAULT_EXCLUDE_DIRS`가 59개 폴더 이름을 어느 깊이에서든 제거하고 `DEFAULT_FILE_EXTENSIONS`가 `py`, `cfg` 외 확장자를 숨깁니다. 문서·빌드 외에 `tests`, `testing`, `scripts`, `tools`, `examples`, `static`, `data`, `locale`, `settings`, `fixtures`, `ci`, `docker`, `vendor`, `libs` 등이 있습니다 | 중간. 정답 파일이 이런 폴더나 확장자에 있으면 도달할 수 없습니다(README도 "그곳의 수정은 도달 불가"라고 적음). 평가기는 정답 패치 파일을 그대로 분모에 두고 도달 가능 비율을 `ground_truth_in_repo_percentage`로 따로 기록합니다. 논문은 이 비율을 보고하지 않습니다 |
| D4 | 하류 수리 주입(SWE-Agent, OpenHands), Masked·Shuffled·Oracle 조건, GPT-5.2 판정자, 패치 없는 검증기, QF 선별, 표 11–19 | **공개되지 않음.** 레시피에는 위치 찾기 루프, 도구, 프롬프트, SWE-bench 채점, 단위 테스트만 있습니다. 문항별 결과, 저장소 스냅샷 pickle, 수리 프롬프트, 소견을 필드로 나누는 코드가 없고 README가 "논문 표를 끝까지 재현하지 않는다"고 적습니다 | **높음(재현성).** 하류 결과(헤드라인)는 공개 코드로 재현할 수 없고 `03`은 표 인쇄값만 검증했습니다. 판정자·검증기 프롬프트는 논문 부록 H에 있습니다 |
| D5 | 499/500문항에서 소견이 나왔고 1문항은 예측 없음(§4.5), 표 18 "평가 가능" 498/500 | `metrics/sherloc.py`: 정답 위치가 없는 문항은 `samples_no_gt`로 빼고 평균에서 제외, 실패·스킵한 문항은 0점으로 평균에 포함 | 낮음. 표 11에 분모 499인 값이 섞여 있는 것(`03` §1)과 같은 종류의 처리 차이일 수 있으나 코드만으로는 확정할 수 없습니다 |
| D6 | §2, 부록 B: 정답을 "(start, end) 줄 구간"으로 표현 | `PatchProcessor.extract_locations_from_patch`: 정답 구간은 정답 패치에서 지워진 줄을 원본 좌표 한 줄씩 모은 뒤 바로 이어진 줄만 병합합니다. 순수 추가는 삽입 지점 한 줄이 구간이 됩니다. 새 파일은 제외 | 낮음~중간. 떨어진 두 줄 수정은 별개 청크라 청크 수가 패치 모양에 의존합니다. 추가만 있는 패치의 정답은 한 줄이라 "포함" 판정이 그 줄을 지나는지에 좌우됩니다. 논문은 이 규칙을 설명하지 않습니다 |
| D7 | 청크 포함은 "엄격한 포함"(부록 B) | 예측이 정답을 완전히 감싸면 길이와 무관하게 만점이고 조임(tightness)을 따로 잰다고 docstring이 의도를 밝힙니다. 파일 전체를 예측해도 coverage recall은 100% | 낮음. 논문이 조임을 함께 보고하므로(DeepSeek-V3의 넓은 구간 10~15%를 직접 언급) 은폐는 아니지만 coverage recall 단독 비교는 무의미합니다 |
| D8 | 논문은 `remove_thinking` 같은 설정을 언급하지 않음 | README에 `++remove_thinking=True`(추론 구간 제거로 문맥 절약)와 `max_seq_length` 기본 262,144가 있음 | 낮음. 논문 실험이 이 설정을 썼는지 모릅니다. 문맥 자르기(`first-and-recent`)와 상호작용하므로 재현 시 확인 항목 |

## 3. 검증 요약

- **구조와 샘플링 설정은 코드와 일치합니다.** 도구, 20턴, 온도 0.99, 자기 복구 5종, 마지막 턴 프롬프트가 같습니다.
- **가장 큰 차이는 D1(지표)과 D4(공개 범위)입니다.** 헤드라인의 하류 이득은 이 코드로 재현되지 않고, 위치 찾기 점수의 "@1"은 순위형 정확도가 아니라 예측 파일 집합의 재현율입니다.
- 정답 패치는 위치 찾기 프롬프트에 들어가지 않습니다(D3의 도달 비율 계산에만 쓰임). 그러나 하류 조건 Oracle GPT-5.2와 판정자는 정답 패치를 보는 설계이고 그 코드는 비공개입니다.
- 단위 테스트는 평가기·지표·파서·도구 실행기·문맥 관리기에 있고 실행하지 않았습니다.

## 4. 재현 제안 (실행하지 않음)

- 비용이 큰 순서로: (a) 공식 코드와 오픈 가중치(Qwen3-30B-A3B-Thinking) 서버로 Lite 일부(예: 30문항 3시드)에서 `file_recall`과 상위 1개 기준 정확도를 모두 계산해 D1의 간극을 직접 재기. 저장소 스냅샷 pickle을 만들어야 하고 모델 서빙(GPU)이 필요해 이 맥에서는 불가. (b) 기존 `.jsonl` 출력이 있다면 `locations`의 첫 항목만으로 재채점(저자에게 요청).
