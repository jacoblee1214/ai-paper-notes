# Video-MME (arXiv:2405.21075) 분석 노트

Fu 외(CVPR 2025 포스터)를 검증 모드로 분석한 노트입니다. 저자 쪽이 공개한 문항·정답 메타데이터(2,700행)와 자막 압축 파일, 논문 표 1-5, 공개 리더보드(52행)로 구성, 정답 분포, 영상 없이 맞히는 규칙, 표 산술, 점수 구분 가능성을 다시 계산했습니다. **모델 추론, 영상·가중치 다운로드, 설치, API 호출은 하지 않았습니다.** 데이터 사용 조건(학술 전용, 재배포 제한)과 논문 라이선스(arXiv 비독점 배포) 때문에 문항 원문, 자막, 영상 식별자, 논문 그림, 공식 코드는 넣지 않았고 집계 수치와 직접 그린 그림만 넣었습니다(arxiv.org/abs/2405.21075, github.com/BradyFU/Video-MME).

## 검증 결과 (요약)

- 구성은 논문과 일치합니다(영상 900개, 문항 2,700개, 구간별 300영상·900문항). 추론 과제 비율은 구간별 19%, 31%, 58%로 길이와 함께 변합니다.
- 정답 위치 수치(25.1/27.2/25.3/22.4%)는 재현되지만 균등하지 않습니다(chi2(3) = 12.9, p = 0.005, 항상 B 27.2%). 한 영상의 세 문항은 정답 글자가 서로 다르게 배치된 흔적이 큽니다(영상 900개 중 세 글자 모두 다른 영상 603개, 독립 기대 336).
- 영상 없이 가장 긴 보기를 고르면 29.5%(Wilson 27.8-31.2), 자막 단어 겹침만으로 33.3%(대조 25.6%)입니다. "Gemini 1.5 Pro 텍스트만 15% 미만"은 필터가 맞힌 문항을 제거한 선택 효과입니다.
- 표 2 단어 수는 글자 라벨 포함 + 일정 오프셋 -0.68로 재현됩니다. 표 4는 Gemini 두 모델의 전체 점수가 구간 평균과 0.33-0.73 어긋나고, 표 5의 영역 칸 72개 중 44개가 공개 문항 수로 만들 수 없는 값입니다.
- 16개 모델이 모두 길이에 따라 떨어지지만(z 2.9-8.7) 과제 구성과 분리되지 않습니다. 표 4 모델 120쌍 중 101쌍, 점수순 인접 15쌍 중 5쌍만 구분됩니다. GPT-4o는 10에서 384프레임으로 +5.7%p, 데이터 교체(v1 대 v3)로 같은 모델 점수가 평균 -0.54%p 움직였습니다.
- 정답이 공개이고 리더보드는 자기 보고입니다. 짧은 구간은 포화에 가깝고 긴 영상+자막 열의 최고는 2024-06 Gemini 1.5 Pro(77.4)가 그대로입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 구성, 표 1-5, 설정, 판 간 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 규모·구성, 표 산술, 정답 위치, 보기 길이·자막 겹침, 구분 가능성, 리더보드·포화 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 공개 자료 대조 D1-D8 |
| `analysis/video_mme_check.py`, `subtitle_overlap_check.py`, `plot_figs.py` | 재계산과 그래프. 결과는 같은 폴더의 json |
| `analysis/surface_logit_cv.py`, `subtitle_rules_ext.py` | 표면 특징 교차검증 로짓, 자막 겹침 규칙 확장 |
| `analysis/leaderboard_snapshot_2026-12-28.json` | 리더보드 52행 전사(video-mme.github.io) |
| `report/figures/` | 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data
curl -L https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/ead1408f75b618502df9a1d8e0950166bf0a2a0b/videomme/test-00000-of-00001.parquet -o data/test-00000-of-00001.parquet
curl -L https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/ead1408f75b618502df9a1d8e0950166bf0a2a0b/subtitle.zip -o data/subtitle.zip
cd analysis && python3 video_mme_check.py && python3 subtitle_overlap_check.py && python3 surface_logit_cv.py && python3 subtitle_rules_ext.py && python3 plot_figs.py
```

입력은 합계 약 8 MB이고 CPU에서 수 초, 메모리는 약 175 MB입니다(numpy, scipy, pandas, pyarrow, matplotlib 필요). 데이터 사용 조건은 저장소 README를 따르십시오.

## 출처와 한계

표 1-5의 값은 논문 v3 PDF의 pdftotext 전사이고 리더보드는 2026-12-28에 웹 페이지를 읽어 옮긴 값입니다(표 4와 겹치는 14행은 논문 값과 일치). 문항별 모델 응답이 공개되지 않아 짝지음 검정과 군집 상관은 계산하지 못했습니다.
