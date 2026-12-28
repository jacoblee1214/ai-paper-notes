"""R1 대조: MASt3R 표 2(논문)와 Map-free 공개 리더보드 행(2026-12-28 열람)을 열별로 비교한다.
공개 페이지에서 읽은 값과 논문 표의 값을 직접 옮긴 것이다. 실행 시 절단(truncate) 일치 여부를 센다."""
import json, math, os
# 열 순서: reproj_px, prec_vcre_%, auc_vcre, med_t_m, med_r_deg, prec_pose_%, auc_pose
paper = {
 "RPR":        (147.1, 40.2, 0.402, 1.68, 22.5, 6.0, 0.060),
 "SIFT":       (222.8, 25.0, 0.504, 2.93, 61.4, 10.3, 0.252),
 "SP+SG":      (160.3, 36.1, 0.602, 1.88, 25.4, 16.8, 0.346),
 "LoFTR+KBR":  (165.0, 34.3, 0.634, 2.23, 37.8, 11.0, 0.295),
 "DUSt3R":     (116.0, 50.3, 0.697, 0.97, 7.1, 21.6, 0.394),
 "MASt3R(auto)": (48.7, 79.3, 0.933, 0.36, 2.2, 54.7, 0.740),
}
board = {  # 리더보드 행 (VCRE<90px, 오차<25cm·5도)
 "RPR":        (147.1, 40.2, 0.402, 1.682, 22.52, 6.1, 0.061),   # RPR [R(6D)+t]
 "SIFT":       (222.9, 25.0, 0.505, 2.930, 61.43, 10.3, 0.253),  # DPT-KITTI & SIFT (Ess.Mat.+D.Scale)
 "SP+SG":      (160.3, 36.2, 0.602, 1.881, 25.44, 16.8, 0.346),  # DPT-KITTI & SuperGlue (Ess.Mat.+D.Scale)
 "LoFTR+KBR":  (165.1, 34.4, 0.635, 2.238, 37.82, 11.1, 0.295),  # KBR++ & LoFTR (PnP)
 "DUSt3R":     (115.8, 50.4, 0.698, 0.989, 7.131, 21.4, 0.394),  # DPT-KITTI & DUSt3R (Ess.Mat.+D.Scale)
 "MASt3R(auto)": (48.79, 79.3, 0.933, 0.368, 2.202, 54.7, 0.740),# MASt3R (Ess.Mat + D.Scale)
}
dec = (1, 1, 3, 2, 1, 1, 3)
def trunc(x, d): return math.floor(x * 10**d + 1e-9) / 10**d
out = {}
for k in paper:
    exact = [abs(p - b) < 1e-9 for p, b in zip(paper[k], board[k])]
    trun = [abs(p - trunc(b, d)) < 1e-9 for p, b, d in zip(paper[k], board[k], dec)]
    maxdiff = max(abs(p - b) for p, b in zip(paper[k], board[k]))
    out[k] = {"열 7개 중 절단 일치": sum(trun), "열 7개 중 완전 일치": sum(exact),
              "불일치 열 인덱스": [i for i, t in enumerate(trun) if not t]}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "leaderboard_check_results.json"), "w"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, v)
