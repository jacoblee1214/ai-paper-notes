# Qwen2.5-VL Technical Report (arXiv:2502.13923, 기술 보고서) 분석 노트

*Qwen2.5-VL Technical Report* (Qwen Team, Alibaba Group, arXiv v1, 2025-02-19)를 토큰 수·영상 토큰 한도·시간 번호 산술, ViT 창 어텐션 FLOPs 검산, 파라미터 재계산, 표 3-9의 내부 정합·기준선 대조·표본 오차 검토, 공식 저장소(`https://github.com/QwenLM/Qwen2.5-VL`)와 transformers 코드의 정적 대조로 다시 확인한 자료입니다. 모델 추론, 학습, 가중치·데이터 다운로드, 설치, API 호출은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv:2502.13923에서 받을 수 있고 arXiv 비독점 배포 라이선스입니다).

## 요약

- 공개 `config.json`으로 센 파라미터 총합은 3B/7B/72B 모두 Hub 안전텐서 합과 정확히 같습니다. 표 1의 3B LLM 중간 크기(4,864 대 11,008), ViT 중간 크기(3B/7B 3,420), 어휘 크기는 공개 값과 다릅니다.
- 창 어텐션의 ViT FLOPs 이득은 448²에서 1.11배, 1080p에서 2.03배, 4K에서 3.83배입니다. 기본 최대 해상도에서 전체 어텐션 4층이 ViT 계산의 51%입니다. 논문에 절제와 지연 측정은 없습니다.
- 영상 상한(프레임 768, 토큰 24,576)이 함께 걸리면 격자당 64토큰(프레임당 224×224)입니다. 절대 시간 MRoPE 번호는 초당 2 간격의 정수 절단이라 해상도 0.5초이고 fps가 4를 넘으면 번호가 겹칩니다.
- 표 6의 10행에서 72B가 1위인 행은 0입니다. GUI의 "large gap"은 Android Control High EM에서 +0.96입니다. 7B·3B "outperform comparable competitors"는 비교 열이 없습니다. Qwen2-VL 보고서와 같은 벤치마크의 기준선 값이 Claude 12행 중 5행, GPT-4o 13행 중 3행에서 달라졌습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 세 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 공식 저장소 표 |
| `analysis/03_analysis.md` | 토큰·영상·시간 번호 산술, 창 어텐션 FLOPs, 파라미터, 표 3-9 통계, 주장 판정 C1-C13 |
| `analysis/04_code_verification.md` | 논문 대 코드·설정 대조 D1-D10 |
| `analysis/token_arith.py`, `token_results.json` | 이미지·영상 토큰, 시간 번호, 파라미터 (표준 라이브러리) |
| `analysis/window_attn.py`, `window_results.json` | ViT 창 어텐션 FLOPs (표준 라이브러리) |
| `analysis/bench_stats.py`, `bench_results.json` | 표 내부 정합, 기준선 대조, Wilson 구간과 MDE (표준 라이브러리) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install matplotlib
python3 analysis/token_arith.py
python3 analysis/window_attn.py
python3 analysis/bench_stats.py
python3 analysis/plot_figures.py
```

`token_arith.py`는 Hub `config.json` 값을 스크립트 안(`CONFIGS`)에 옮겨 두었고 가중치는 필요 없습니다. `bench_stats.py`의 문항 수 중 일부는 Hugging Face datasets-server의 `size` API로 확인했고(`hf_checked`), 나머지는 기억으로 적은 값(`recalled`)이라 구간 판정은 참고용입니다.

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스(nonexclusive-distrib/1.0)로 올라 있어 CC BY가 아닙니다. 그래서 논문 그림을 싣지 않았습니다. PDF 텍스트에는 회사 저작권 문구가 없습니다.
- 공식 코드는 `github.com/QwenLM/Qwen2.5-VL`(Apache-2.0)과 `huggingface/transformers`(Apache-2.0)에 있습니다. 이 폴더에는 그 코드를 넣지 않았습니다.
- 모델 가중치는 7B가 Apache-2.0, 72B가 Qwen 라이선스입니다(Hugging Face 표기). 받지 않았습니다.
