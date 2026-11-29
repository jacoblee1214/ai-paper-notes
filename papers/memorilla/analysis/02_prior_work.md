# 02. 선행 연구와 관계

## 1. 계보

| 흐름 | 대표 | Memorilla와의 차이 |
|---|---|---|
| 텍스트 선택형 메모리 | RAG(Lewis 2020), MemGPT, Mem0, A-MEM, MemoRAG | 선택한 텍스트를 문맥에 넣음. Memorilla는 텍스트를 넣지 않음 |
| 질문 무관 잠재 압축 | ICAE, AutoCompressors, IC-Former, gist tokens, ComMer | 질문 없이 만든 토큰. Memorilla는 질문 조건화 |
| 질문 조건 잠재 압축 | xRAG(문서 1개를 토큰 1개로), Perceiver·BLIP-2 Q-Former(구조 원형) | Memorilla는 전체 모음을 읽고 슬롯 16개로 |
| 모델 내부 상태 메모리 | LongMem, MemoryLLM, M+, Cartridges, Titans | 모델에 묶이고 LLM이나 캐시 학습 필요. Memorilla는 입력 임베딩 공간이라 디코더 불변 |
| 문서 임베딩을 접두로 | User-LLM, Embedding-to-prefix, CLaRa | 가장 가까운 선행. 사용자 임베딩을 접두로 넣음(논문 관련 연구 절 참조) |

구성 요소 출처: 슬롯과 교차 어텐션 블록은 Perceiver(Jaegle 2021)의 잠재 배열 설계를 따른다고 논문이 밝힙니다. RL은 GRPO(Shao 2024)와 SkyRL(Cao 2025). 평가 데이터는 PersonaMem-v2, LaMP, NarrativeQA, TriviaQA, FactKG, PubMedQA와 저자가 만든 합성 벤치마크 PV4입니다.

## 2. 가까운 대안과 비교 가능성

논문에 직접 비교가 있는 것: RAG-1/5/50, 전체 문맥, LLMLingua-2, xRAG(재구현), Mem0, MemoRAG, ComMer(보고값만, 디코더가 Gemma-2b라 직접 비교 불가). 없는 것: Cartridges, M+, CLaRa(관련 연구에서만 언급), 질문 무관 학습 접두(소프트 프롬프트) 대조, RAG와 Memorilla의 결합(그림 5의 합집합 오라클만 있음).

## 3. 이 저장소의 관련 분석


## 4. 자료 표

| 항목 | 값 |
|---|---|
| 논문 라이선스 | CC BY 4.0 (arXiv abs 페이지, 2026-11-29) |
| 코드 | github.com/snap-stanford/memorilla, Apache-2.0, 별 1,641, 마지막 push 2026-11-25, 커밋 084bd1a |
| 데이터 | HF `memorilla/Memorilla-Data`(약 320 GiB, 대부분 임베딩), 각 설정은 원본 데이터 라이선스 유지 |
| PV4 | CC BY 4.0, 합성(실사용자 없음) |
| 체크포인트 | HF `memorilla/Memorilla-Qwen3-8B`(stage1, stage2, stage3 epoch-00, pv4, pmv2) |
| RL | 외부 포크 `Adibvafa/SkyRL-Memorilla`(커밋 0ce9767 고정), 이 저장소에는 데이터·평가 스크립트만 있음 |
| 하드웨어 | 4xH100 약 19시간(학습 3단계), 평가 한 번 약 15분 |
