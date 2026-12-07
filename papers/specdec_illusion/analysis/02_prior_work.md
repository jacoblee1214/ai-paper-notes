# 02. 선행 연구, 계보, 자료

## 1. 계보

```
Blockwise decoding (2018)  ──►  Speculative decoding (Leviathan 외 2211.17192, Chen 외 2302.01318)
                                      │  식 (1): (1 − α^{k+1}) / ((1 − α)(kc + 1))
        ┌─────────────────────────────┼──────────────────────────────────┐
  초안 모델 계열                  초안 헤드 계열                    무학습·비LLM 제안
  SpecInfer 2305.09781(트리),     Medusa 2401.10774,                prompt lookup / n-gram (Saxena 2023),
  DistillSpec 2310.08461,         EAGLE (ICML 2024), EAGLE-2         PLD+ 2412.01447, REST 2311.08252
  Online SD 2310.07177            2406.16858, EAGLE-3 (NeurIPS 2025) lookahead 2402.02057
                                  MTP (DeepSeek-V3 2412.19437, GLM-4.5 2508.06471: 사전학습에서 공동 학습)
                                      │
 서빙 관점의 SD:  Liu 외 2406.14066(goodput: 부하에 따라 제안 길이를 조절, 같은 제1저자)
                  ▼
 이 논문(2601.11580): 프로덕션 엔진(vLLM)에서 배치별 속도 향상, 시간 분해, 수락 길이 분포, 오라클 상한
```

- **이 논문의 위치.** 새 알고리즘이 아니라 **측정 논문**입니다. 새로움은 (i) vLLM에서 다섯 변형을 한 틀로 비교한 것, (ii) 배치 1–128의 감소 곡선, (iii) 위치별 수락 길이로 만든 오라클 상한과 두 방법의 결합 상한입니다.
- **가장 가까운 선행.** Liu 외(2024) "Optimizing Speculative Decoding for Serving LLMs Using Goodput"(arXiv:2406.14066)가 "큰 부하에서는 SD가 오히려 느려질 수 있다"를 이미 보였고, 이 논문의 §1과 §3.2가 그 결과와 "일치한다"고 인용합니다. 따라서 **"배치가 커지면 이득이 준다"는 새 발견이 아니라 정량 확인**입니다. 새 정보는 변형 5종 × 데이터셋 × 모델의 크기입니다.
- **구성 요소별 출처.** 식 (1)과 가정: Leviathan 외 2023(`../speculative_decoding/`). 연속 배칭·KV 관리: Kwon 외 2023(`../pagedattention/`). 비결정성: He 2025(Thinking Machines 블로그), 이 저장소 `../llm_nondeterminism/`. 적응 제안 길이 휴리스틱: Gante 2023(HF assisted generation 블로그). BLEU 겹침: Papineni 2002. 트리 검증: SpecInfer, EAGLE 트리, SGLang.

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../speculative_decoding/` | 원 논문(구현 모드). 식 (1)·Thm 3.8의 유도, "병렬 검증은 공짜" 가정이 CPU에서 깨지는 것(1토큰 → 2토큰 호출이 4.5–6배)을 이미 확인. **이 논문은 같은 가정이 GPU 배치 크기로 깨지는 것을 실측한 쪽**입니다(`03` §4) |
| `../pagedattention/` | vLLM의 KV 관리 원전. 이 논문의 "모든 기본 최적화"의 한 축이지만 코드에서는 prefix caching이 꺼져 있습니다(`04` D5) |
| `../flashattention/` | FLOP/byte 기준으로 "메모리 한계 대 연산 한계"를 가르는 틀. `03` §4의 roofline이 같은 틀입니다 |
| `../streamingllm/` | KV를 줄이는 근사 방법. 긴 문맥에서 SD와 어떻게 만나는지는 `03` §9 |
| `../llm_nondeterminism/` | 이 논문 Table 1의 생성 길이 변동을 호스팅 API의 T=0 비결정성과 같은 현상으로 보는 근거 |
| `../agents_that_matter/` | "비용을 통제하지 않은 비교는 오해를 부른다"는 평가 비판. 이 논문의 "시제품·bs=1 평가"가 같은 유형의 측정 타당도 문제입니다 |
| `../eval_error_bars/` | 점 추정 + 오차 막대 권고. 이 논문에는 오차 막대가 없습니다 |
| `../gptq/`, `../awq/` | 가중치 양자화는 메모리 한계 지점을 옮깁니다(W4A16이면 ridge가 1/4). `03` §9 |


## 3. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 크기 | 비고 |
|---|---|---|---|---|---|---|
| 논문(proceedings) | `proceedings.mlsys.org/paper_files/paper/2026/file/554e056f…-Paper-Conference.pdf` | "Copyright 2026 by the author(s)" | | | 15.7 MB | 분석 판 |
| arXiv | `arxiv.org/abs/2601.11580` | **CC BY 4.0** | | v2 2026-03-18 | 15.8 MB(v2) | |
| vLLM 포크 | `github.com/SpecDecode-Bench/vllm` | Apache-2.0 | 2 | 2026-08-03 | 98.5 MB(전체) | 분석 브랜치 `perf/e2e-v0.10.1.1`(HEAD `f967d11`). 이 가운데 `scripts/`만 정적으로 읽음(`gh api`) |
| 시뮬레이터 | `github.com/SpecDecode-Bench/simulator` | **없음** | 14 | 2026-04-01 | 1.5 MB + 데이터 8.8 MB | `repo/simulator/`에 얕게 clone, HEAD `2fdccbd`. 코드는 읽기만, **계수 숫자만** 우리 재계산에 옮김 |
| 웹사이트 | `github.com/SpecDecode-Bench/specdecode-bench.github.io` | 없음 | 5 | 2026-04-02 | 40 MB(이미지) | `repo/website/`, HEAD `fb0e242`. 본문 요약 글만 읽음 |

- 모든 clone은 `repo/`(gitignore)에 있고 실행하지 않았습니다. 시뮬레이터 저장소에는 라이선스 파일이 없으므로 **코드와 트레이스를 게시본에 넣지 않습니다.**
- 공개 트레이스(`data/llama3.1-8B/combined_*.jsonl`, 4개 파일, 문항 300·500·310·300개, 요청마다 프롬프트·생성 토큰 id와 위치별 `acc_len`)는 Llama3.1-8B의 H100 측정입니다. 다른 모델의 트레이스는 없습니다.
