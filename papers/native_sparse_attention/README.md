# Native Sparse Attention (arXiv:2502.11089) 분석 노트

Yuan 외 DeepSeek-AI·북경대(ACL 2025 본회의, Best Paper)를 검증 모드로 분석한 노트입니다. 공식 코드가 없어 논문의 표·그림 수치, 설정값, 제3자 구현(`fla-org/native-sparse-attention`, MIT, 정적으로만 읽음)으로 **산술과 표 재계산**을 했습니다. **모델 추론, 학습, 합성 시뮬레이션, 가중치 다운로드, 설치는 하지 않았습니다.** 논문 그림은 ACL Anthology 판(CC BY 4.0)에서 가져온 도식과 차트이고 캡션에 출처를 적었으며, 나머지 그림은 직접 그린 것입니다. 원문 PDF는 넣지 않았습니다. 원문은 arxiv.org/abs/2502.11089 에서 받을 수 있습니다.

## 검증 결과 (요약)

- 표 4의 접근량은 모든 칸이 s/16 + 1536과 정확히 같고 기대 배수 11.64가 맞지만, **디코딩 11.6배는 접근량 비율이며 지연 측정이 아닙니다.** attention 비중 70-80%에서 종단 가속은 2.8-3.7배이고 70%는 배치 3 이상(가중치 6 GB 가정)에서 성립합니다.
- 그림 6에서 읽은 학습 배수는 9.05(순전파), 6.01(역전파)로 논문 표기와 일치하고 순전파는 연산량 상한 9.17의 99%입니다. 역전파는 상한의 46-66%입니다.
- NSA는 KV 캐시를 줄이지 않습니다(독립 K, V로 64k에서 Full의 1.07배). 줄어드는 것은 읽는 양입니다.
- 표 1은 9칸 중 7칸에서 NSA가 높고 평균 +0.013이지만 구간이 0을 걸치며(표준 평가셋 크기 가정), LongBench 평균 +0.032는 구간 [+0.003, +0.060]이고 부분집합 10/21만 보입니다. AIME는 문항 30개에서 유의하지 않습니다.
- 사전학습 토큰 수 260B 대 270B 불일치, 활성 3B는 attention 포함 시 4.4B, 식 9의 인덱스 의문이 있습니다. 제3자 구현은 독립 K, V와 학습 압축 MLP를 구현하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 표, 한계, arXiv와 Anthology 판 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(MoBA, DSA 보고서, 독립 재학습 등 본문), 자료 표 |
| `analysis/03_analysis.md` | 접근량·KV·연산량 산술, 표 재계산과 통계 |
| `analysis/04_code_verification.md` | 제3자 구현 대조 D1-D9, 주장 검증 C1-C15 |
| `analysis/nsa_checks.py`, `nsa_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/nsa_toy_check.py`, `nsa_toy_results.json` | 길이 256 작은 텐서 결정적 검산 |
| `analysis/inputs.json`, `fig_reads.json`, `read_figures.py` | 입력(설정값, 표 수치, 평가셋 크기), 그림에서 읽은 값과 읽는 스크립트 |
| `analysis/fig_reads_anthology.json`, `read_figures_anthology.py` | Anthology 판 그림에서 읽은 값과 arXiv 판 값과의 대조(`paper/anthology.pdf` 필요, pymupdf) |
| `analysis/plot_figs.py` | 그래프 |
| `report/figures/` | 직접 그린 그림 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/nsa_checks.py && python3 -I analysis/nsa_toy_check.py && python3 -I analysis/plot_figs.py
```

검산은 CPU에서 1초 미만이고 메모리는 약 20 MB입니다(numpy, scipy, matplotlib 필요). `analysis/read_figures.py`는 원문 PDF(`paper/paper.pdf`, arXiv v2)가 있어야 돕니다(pymupdf). 평가셋 크기는 논문에 없어 공개 표준 크기를 썼고 출처 설명은 `inputs.json`의 `_sources`에 있습니다.

## 출처와 라이선스

논문 arXiv 판은 비독점 배포 라이선스이고 ACL Anthology 판(2025.acl-long.1126)은 CC BY 4.0입니다. `report/figures/paper_fig*.png`는 Anthology 판 PDF에서 잘라 온 도식과 차트이며 CC BY 4.0입니다(저자 표시: Yuan 외). 이 폴더의 분석과 스크립트는 논문의 표 수치와 설정값을 다시 계산한 것이며 논문의 본문을 옮기지 않았습니다. 인용한 외부 값(제3자 구현의 설정)은 각 저장소의 것입니다.
