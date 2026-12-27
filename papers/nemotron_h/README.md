# Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models (arXiv:2504.03624) 분석 노트

NVIDIA 기술 보고서(arXiv v4)를 검증 모드로 분석한 노트입니다. 논문 구현 저장소가 없어서(체크포인트와 Hugging Face 모델 파일만 공개) **논문의 표와 산술을 다시 계산하고 공개 `config.json`과 모델 코드를 정적으로 대조**했습니다. 계산은 표준 라이브러리만 쓰는 CPU 산술입니다(1초 미만, 메모리 약 13 MB). **모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드, 설치는 하지 않았습니다.** 논문 PDF에 "(c) 2025 NVIDIA. All rights reserved." 고지가 있어 논문 그림과 원문 PDF는 넣지 않았고, 그림은 모두 직접 그린 것입니다.

## 학회 표기

학회 표기 없음, 기술 보고서·블로그. ICLR 2025·2026, NeurIPS 2025·2026, ICML 2025·2026의 공식 목록(각 virtual 사이트의 orals-posters JSON, 2026-12-27 확인)에서 제목에 nemotron이 든 항목을 찾았으나 이 논문은 없었습니다. 저자란은 "NVIDIA" 하나입니다.

## 검증 결과 (요약)

- 공개 설정에서 계산한 총 파라미터 8,100,852,736 / 46,791,554,816 / 56,324,350,464가 Hugging Face 헤더 총합과 정확히 같고 그림 2가 8B·56B 층 패턴과 일치합니다. 47B의 층 수 서술(Mamba 44, FFN 49)은 공개 체크포인트(45, 48)와 다릅니다.
- 토큰당 KV 원소 수는 56B가 20,480으로 Qwen-2.5-72B와 Llama-3.1-70B(163,840)의 8분의 1입니다. Mamba 상태가 시퀀스당 0.42 GiB(bf16)라 문맥 약 1.1만 토큰 아래에서는 상태가 KV보다 큽니다.
- 처리량 2.4배·1.8배·3배는 GPU 수와 정밀도가 없어 메모리 roofline 범위(56B 대 Qwen-72B 1.7-7.4배)로 확인도 부정도 못 합니다.
- 표 4는 문항 수 가정 하에서 56B가 Qwen-72B에 5개 과제 앞서고 5개 뒤지고 7개는 오차 안입니다. 표 5의 하이브리드 대 Transformer는 8개 높고 7개 낮으며 독립 기준 유의한 과제는 1개입니다.
- FP8 근거는 8B Transformer 한 쌍의 단일 실행이고, MiniPuzzle의 "약 300배"는 238-317배, 후보 순위는 증류 전후로 뒤집힙니다. §5.3의 "Qwen3-32B를 비코딩 전부에서 앞선다"는 표 11에서 AIME25와 Arena Hard가 어긋납니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(일부 본문, 일부 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 산술 검산과 표 재계산 |
| `analysis/04_code_verification.md` | 논문과 공개 설정·모델 코드의 차이 D1-D14, 주장 검증 C1-C16 |
| `analysis/nemotron_checks.py`, `nemotron_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/plot_figs.py` | 그래프 |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

검산 스크립트는 공개 `config.json` 몇 개(각 1-2 KB)를 `repo/hf8b/`, `repo/hf47b/`, `repo/hf56b/`와 `data/`에 받아 둔 뒤 돕니다. 이 노트에는 설정 파일을 넣지 않았습니다(모델 라이선스 때문입니다). 받을 곳은 `huggingface.co/nvidia/Nemotron-H-{8B,47B,56B}-Base-8K`(hf8b, hf47b, hf56b), `Qwen/Qwen2.5-{72B,7B}`, `NousResearch/Meta-Llama-3.1-{70B,8B}`의 `config.json`이고 `data/`에는 `Qwen_Qwen2.5-72B.json`처럼 `/`를 `_`로 바꾼 이름으로 저장합니다. Llama-3.1-405B는 Llama 3 논문 표 3의 값을 코드에 적었습니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/nemotron_checks.py && python3 -I analysis/plot_figs.py
```

그래프는 matplotlib이 필요합니다. 벤치마크 문항 수는 원 데이터셋의 정의상 값(논문에 없음)을 가정했고, 표본 오차 판정은 이 가정에 달렸습니다.

## 출처와 라이선스

논문은 arXiv abs 기준 CC BY 4.0이지만 PDF에 NVIDIA 저작권 고지가 있어 논문 그림은 싣지 않았습니다. 이 폴더의 분석과 스크립트는 논문의 표 수치와 공개 설정에서 다시 계산한 것입니다. 모델 가중치의 라이선스는 NVIDIA Internal Scientific Research and Development Model License입니다.
