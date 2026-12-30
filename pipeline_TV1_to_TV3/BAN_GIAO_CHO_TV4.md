**Bàn giao dữ liệu TV3 → TV4**  
Tài liệu mô tả cấu trúc đầu ra chuẩn của **pipeline TV1 → TV2 → TV3** bàn giao cho  **TV4** (vẽ heatmap, phân tích lưới chiến thuật 3×3, dựng video đối chiếu và kiểm thử độc lập).  
**1. Các tệp bàn giao (**outputs/<video_id>/ **)**  
| | |  
|-|-|  
| **Tệp** | **Vai trò** |   
| **trajectory_tv3_clean.csv** | Bảng quỹ đạo chính sau chiếu Homography và lọc hậu kỳ 6 tầng (7 cột). |   
| **trajectory_tv3_stats.json** | Metadata kiểm chứng chất lượng, FPS, thời lượng đánh thực và tham số chuẩn hóa. |   
| tv1_calibration/check_homography_<video_id>.jpg | Ảnh đối chiếu 20 điểm vạch sân BWF từ TV1. |   
| tv2_intermediate/ | Dữ liệu trung gian từ TV2 (coords_all.csv, coords_valid.csv, heatmap_bwf.png, qa_samples.jpg, summary.json). |   
   
**2. Cấu trúc 7 cột của **trajectory_tv3_clean.csv  
frame_id,time_s,X_m,Y_m,court_y_m,is_valid,reason  
 0,0.0000,,,,0,replay_or_missing  
 114,3.8000,0.2999,3.8573,10.5573,1,ok  
 116,3.8667,0.3925,3.8548,10.5548,1,ok  
   
| | | |  
|-|-|-|  
| **Cột** | **Kiểu** | **Ý nghĩa** |   
| frame_id | int | Chỉ số khung hình trong video gốc. |   
| time_s | float | Mốc thời gian thực (giây), đồng bộ theo FPS đọc từ trajectory_tv3_stats.json. |   
| X_m | float (trống nếu lỗi) | Tọa độ ngang trên nửa sân gần chuẩn BWF (0.00 m – 6.10 m; vùng đơn 0.46 m – 5.64 m). |   
| Y_m | float (trống nếu lỗi) | Tọa độ dọc trên nửa sân gần chuẩn BWF (0.00 m = lưới **NET**, 6.70 m = cuối sân  **BASELINE**). |   
| court_y_m | float (trống nếu lỗi) | Tọa độ dọc quy đổi theo toàn sân 13.40 m (court_y_m = Y_m + 6.70). |   
| is_valid | 0 / 1 | Cờ hợp lệ. **TV4 chỉ vẽ heatmap & tính lưới ** **3×3** ** trên các dòng ** **is_valid == 1** **.** |   
| reason | str | Nhãn trạng thái của từng khung hình (xem bảng dưới). |   
   
**Các giá trị phổ biến của cột **reason  
- is_valid == 1:  
  - ok: Điểm hợp lệ sau chiếu phối cảnh và làm mượt Kalman RTS-Jacobian.  
  - jump_fix: Điểm bật nhảy Smash đã được sửa lệch thị sai.  
  - interpolated: Điểm được nội suy tuyến tính cho đoạn mất dấu ngắn.  
- is_valid == 0:  
  - replay_or_missing: Cảnh quay chậm/cận mặt/chuyển cảnh hoặc TV2 mất dấu.  
  - dead_time_idle: Khoảng nghỉ/đi bộ giữa các pha cầu.  
  - short_fragment: Đoạn hợp lệ quá ngắn, bị loại khi lọc pha đánh thực.  
**3. Các trường chính trong **trajectory_tv3_stats.json  
| | |  
|-|-|  
| **Trường** | **Ý nghĩa** |   
| total_frames, fps, video_duration_s | Tổng số khung, tốc độ khung hình thực và thời lượng video nguồn. |   
| valid_frames, valid_ratio_pct | Số khung is_valid == 1 và tỉ lệ giữ lại (%). |   
| active_play_duration_s | Thời lượng đánh cầu thực (dùng đồng bộ đồng hồ trên video TV4). |   
| outliers_rejected | Số điểm nhảy nhiễu vượt ngưỡng sinh học bị loại. |   
| jump_smash_frames_fixed | Số khung bật nhảy Smash đã hiệu chỉnh. |   
| short_gap_frames_interpolated | Số khung mất dấu ngắn đã nội suy. |   
| kalman_applied | true nếu đã áp dụng làm mượt Kalman RTS kèm Jacobian. |   
| validation | Trạng thái kiểm soát đầu vào (ok, fps_source, tv1_frame_size, rescaled_tv2, y_origin_offset_m = 6.7, det_H_m, warnings). |   
   
**4. Quy ước hệ tọa độ chuẩn BWF**  
- **Kích thước nửa sân gần:** rộng 6.10 m (X_m), dài 6.70 m (Y_m).  
- **Vùng đánh đơn:**X_m ∈ [0.46, 5.64], vạch giao cầu ngắn Y_m = 1.98 m, lưới ở trên (Y_m = 0 m), cuối sân ở dưới (Y_m = 6.70 m).  
- **Chuyển đổi sang toàn sân:**court_y_m = Y_m + 6.70 (khớp y_origin_offset_m = 6.7).  
**5. Code mẫu đọc dữ liệu trong TV4**  
import json  
 from pathlib import Path  
 import pandas as pd  
   
 match_dir = Path("pipeline_TV1_to_TV3/outputs/match1_denmark_test")  
   
 # Đọc metadata  
 with open(match_dir / "trajectory_tv3_stats.json", "r", encoding="utf-8") as f:  
     stats = json.load(f)  
   
 active_s = stats["active_play_duration_s"]  
 fps = stats["fps"]  
   
 # Đọc và lọc điểm hợp lệ  
 df = pd.read_csv(match_dir / "trajectory_tv3_clean.csv")  
 valid = df[df["is_valid"] == 1].dropna(subset=["X_m", "Y_m"]).copy()  
   
 # Kiểm tra phân bố trạng thái  
 print(f"Active play: {active_s:.2f}s | FPS: {fps} | Valid rows: {len(valid)}")  
 print(df["reason"].value_counts())  
   
**6. Lệnh kiểm tra nhanh phía TV4**  
# Kiểm toán bảng quỹ đạo TV3  
 python tv4_heatmap_eval/src/audit_tv3.py  
   
 # Chạy TV4 xuất heatmap, lưới 3x3 và video  
 python tv4_heatmap_eval/run_tv4_for_match.py --match-id match1_denmark_test  
   
