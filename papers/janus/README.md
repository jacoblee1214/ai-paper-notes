# Janus (arXiv:2410.13848, CVPR 2025 포스터) 분석 노트

Wu 외(DeepSeek-AI)의 주장 "이해용과 생성용 시각 인코딩을 나누면 통합 모델의 이해 성능 손실이 줄고 생성도 경쟁력이 있다"를 논문 v1에 인쇄된 표, 공식 코드(`https://github.com/deepseek-ai/Janus`)의 정적 읽기, GenEval 공개 프롬프트로 다시 확인했습니다. 모델 추론, 학습, API 호출, 설치는 하지 않았고 가중치와 데이터는 받지 않았습니다. 논문은 `https://arxiv.org/abs/2410.13848`에서 받을 수 있습니다.

## 요약

- 통합 학습으로 잃는 이해 성능이 공유 인코더에서 분리 인코더로 가며 MMBench 9.4 → 1.2점, SEED 5.9 → 1.1점으로 줄었습니다(이중 차이 8.2, 4.8점, Holm 보정 뒤 p < 1e-4). POPE는 2.6점, MMMU는 구분되지 않습니다. 절제 A–C의 학습량이 논문에 없고 단일 실행입니다.
- D(Janus) 대 B(공유)의 큰 격차는 인코더 사전학습과 크기 차이가 섞여 "분리"의 효과로만 읽을 수 없습니다.
- LLaVA-v1.5 7B 대비 8개 열에서 4승 4패이고 MM-Vet(+3.2)은 구분되지 않습니다. "Show-o 대비 GQA 30%"는 +21.4%이며 Show-o-512와는 +1.1점입니다.
- GenEval 0.61의 우위는 위치와 색 속성에서 오고 개수는 Show-o보다 낮습니다.
- 공개 코드는 추론뿐이고 학습, 생성 평가, 절제 코드가 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 표, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D8, 주장 검증 C1-C8 |
| `analysis/recompute.py`, `plot_figures.py`, `recompute_results.json` | 재계산, 그래프, 결과 |
| `report/figures/` | 원문 그림 2(CC BY 4.0)와 우리가 그린 그래프 3장 |

## 재실행

```bash
# matplotlib 필요(재계산은 표준 라이브러리만)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 1초 이내, 인쇄값만 사용
python3 -I analysis/plot_figures.py   # report/figures/ 에 그림 세 장을 씀
```

`recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 벤치마크 문항 수는 논문에 없어 공개 표준 분할 크기를 가정했습니다.

## 출처와 라이선스

논문은 arXiv에서 CC BY 4.0이고 PDF에 회사 저작권 고지가 없어 도식인 그림 2(`report/figures/paper_fig2.png`)만 넣었습니다(Wu 외, arXiv:2410.13848, CC BY 4.0). 나머지 그림과 결과 JSON은 인쇄값에서 우리가 계산·작성한 것입니다. 공식 코드와 원문 PDF는 넣지 않았습니다.
