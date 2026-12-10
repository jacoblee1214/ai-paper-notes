# VG3R (arXiv:2611.28520) 분석 노트

*VG3R: Video Generation Model for Feed-Forward 3D Reconstruction*(Jingong Chen, Qingwen Zhang 외, arXiv v2, 학회 표기 없음)의 표, 식, 비용, 통계, 공개 코드를 검증한 자료입니다. **모델 추론, 가중치·데이터 다운로드, 설치, 공식 코드 실행은 하지 않았고** 공개 코드(github.com/KTH-RPL/VG3R, 커밋 338285a)는 정적으로만 읽었습니다. 논문은 arXiv CC BY 4.0입니다. 사진·렌더가 든 그림은 넣지 않았고 논문 그림은 순수 차트인 그림 11 하나이며(Chen 외, CC BY 4.0), 나머지 그림은 모두 직접 그린 차트입니다. 원문은 arxiv.org/abs/2611.28520(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1-6, 부록 B), 표 요약, 주장 대 근거 위치, 한계, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 이 저장소 분석과의 관계, 코드·자료 표 |
| `analysis/03_analysis.md` | 표 1 재계산과 순위, 클립 이동 유도(sympy), L_dec 불변성, 파라미터·FLOPs, 속도 주장, 표 간 일관성, 시퀀스별 군집 구간, 절제 해석 |
| `analysis/04_code_verification.md` | 공개 범위, 논문 대 코드 D1-D14, 주장 검증 C1-C13, 논문 내부 관찰 N1-N8 |
| `analysis/vg3r_recompute.py`, `vg3r_results.json` | 재계산 스크립트와 결과. 입력 `paper_vg3r_per_seq.json`은 공식 저장소 `eval/reference/paper_vg3r.json` 사본(MIT 저장소의 저자 공개 파일, 39 KB) |
| `analysis/plot_figures.py`, `report/figures/` | 직접 그린 차트 5장과 논문 그림 11 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/vg3r_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 1초 안팎이고 메모리는 약 15 MB입니다(numpy, scipy, sympy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표와 `paper_vg3r_per_seq.json`입니다. 난수는 시드 고정 부트스트랩(10,000회)에만 쓰고 학습 반복은 없습니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0입니다. 공개 코드는 MIT이고 가중치(Hugging Face Jingong/VG3R)는 CC BY-NC 4.0이며 이 폴더에는 코드와 가중치를 넣지 않았습니다. `paper_vg3r_per_seq.json`은 MIT 저장소의 파일을 그대로 복사한 것입니다. 이 폴더의 분석과 스크립트는 논문 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
