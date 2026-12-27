# 2 OLMo 2 Furious (arXiv:2501.00656) 분석 노트

Team OLMo의 OLMo 2(COLM 2025)를 검증 모드로 분석한 노트입니다. 공식 설정 9개(7B·13B)와 32B 스크립트·어닐링 경로 목록, 모델 카드, 논문 v1 PDF를 정적으로 읽고 논문 표를 다시 계산했습니다. **모델 학습·추론, 가중치·데이터 다운로드, 코드 실행은 하지 않았습니다.** 논문은 CC BY 4.0이라 차트인 그림 1, 2, 4, 7, 11을 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF, 공식 코드, 받은 설정 파일은 넣지 않았습니다.

## 검증 결과 (요약)

- 설정으로 센 매개변수가 HF 총합과 정확히 같고(7B 7,298,617,344, 13B 13,716,198,400, 32B 32,234,279,936), 6ND와 표 7·16 평균 37행, 표 19가 맞습니다. 표 6의 Qwen 2.5 32B FLOPs 16.0은 6ND 35.1이고, OLMo 2 32B 행은 표 9·모델 카드와 다릅니다(MMLU-Pro 46.9 대 43.3, WinoG 83.0 대 78.7).
- "계산량 파레토 앞선"은 FLOPs를 공개한 모델 안에서 7B·32B에 성립하고 13B는 Gemma 2 9B와 구별되지 않습니다(+0.4, z 0.9). 개발 중 실험과 FLOPs 미공개 모델은 6ND에 반영되지 않습니다.
- 공개 13B 사전학습 설정은 표 3과 학습률(3.0e-4 대 9.0e-4)과 워밍업(1000 대 2000 스텝)이 다릅니다. 표 13의 100B·300B 믹스 구성도 설정과 어긋납니다.
- 중간학습 이득은 +9.9(7B), +9.4(13B), +7.0(32B)이고 GSM8K가 대부분입니다. 소핑은 OLMES MCF 평균 +1.15점이지만 믹스 E의 GSM*은 −17.5점입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 코드·설정 대조 D1-D17, 주장 검증 C1-C14 |
| `analysis/olmo2_tables.py`, `recompute_tables.py`, `recompute_results.json` | 표 입력, 재계산, 결과 |
| `analysis/config_checks.py`, `config_results.json` | 설정 파일 대조 |
| `analysis/card_vs_paper.py`, `card_vs_paper_results.json` | 표 6과 모델 카드 200칸 대조 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1, 2, 4, 7, 11과 직접 그린 그래프 |

## 재실행

```bash
mkdir -p data/configs data/hf data/anneal32
for f in OLMo2-7B-stage1.yaml OLMo2-13B-stage1.yaml OLMo2-7B-stage2-seed42.yaml OLMo2-7B-stage2-seed42069.yaml OLMo2-7B-stage2-seed666.yaml OLMo2-13B-stage2-seed1110-100B.yaml OLMo2-13B-stage2-seed2662-100B.yaml OLMo2-13B-stage2-seed6209-100B.yaml OLMo2-13B-stage2-seed2662-300B.yaml; do
  gh api -H "Accept: application/vnd.github.raw" repos/allenai/OLMo/contents/configs/official-1124/$f > data/configs/$f; done
for m in OLMo-2-1124-7B OLMo-2-1124-13B OLMo-2-0325-32B; do curl -s https://huggingface.co/allenai/$m/raw/main/config.json > data/hf/${m}_config.json; done
curl -s https://huggingface.co/allenai/OLMo-2-0325-32B/raw/main/README.md > data/hf/OLMo-2-0325-32B_README.md
for f in dolmino50.txt dolmino100.txt dolmino300.txt; do
  gh api -H "Accept: application/vnd.github.raw" repos/allenai/OLMo-core/contents/src/scripts/train/OLMo2/anneal/$f > data/anneal32/$f; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/recompute_tables.py && python3 analysis/config_checks.py && python3 analysis/card_vs_paper.py && python3 analysis/plot_figs.py
```

실행은 CPU 수 초, 메모리 100 MB 안팎입니다(numpy, matplotlib). 설정 파일 9개는 약 1.3 MB입니다. 논문 그림 1, 2, 4, 7, 11은 `report/figures/`에 이미 있으므로 `plot_figs.py`는 직접 그린 그래프만 다시 만듭니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 코드(OLMo, OLMo-core)와 모델은 Apache-2.0, 데이터(olmo-mix-1124, dolmino-mix-1124)는 ODC-BY입니다.
