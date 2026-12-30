# Badminton Singles Activity Heatmap (TV1 -> TV2 -> TV3 -> TV4)

- **Video demo (YouTube):** https://youtu.be/453MO3eet74
- **Link dữ liệu (Data):** (https://drive.google.com/file/d/1g9rhnse0buPtlGLXhSEVEMwO9GZZ6oNl/view?usp=sharing)
- **Link nộp báo cáo:** https://docs.google.com/document/d/15BRsoINA0n5nv5NDU9HKvKfZ8BwSKtgv/edit?usp=sharing&ouid=101782195739923253816&rtpof=true&sd=true

Hệ thống xây dựng **Bản đồ nhiệt 2D chuẩn sân BWF (`6.10 m × 6.70 m`, vùng đơn `0.46–5.64 m`)** và phân tích chiến thuật lưới `3×3` (tối đa `600 s` đánh thực).

- **Trọng số mô hình:** `0%` pretrained (tự huấn luyện từ đầu)
- **Dung lượng model:** `~1.45 MB` / `100 MB` (`foot_cnn_best.pt`: `1.33 MB`, `near_court_matrix.npz`: `125 KB`)
- **Quy ước trục:** `NET (Y = 0 m)` ở trên, `BASELINE (Y = 6.70 m)` ở dưới, vạch giữa `1.98 m -> 6.70 m`

## Kết quả kiểm chứng

### 1. Blind test (`match1_denmark_test`, đối chiếu `H_gt` 8 điểm)

| Chỉ số | Giá trị |
| :--- | :---: |
| TV1 (`H_tv1` vs `H_gt`, lưới vùng đơn) | Mean **`1.62 cm`** |
| End-to-End TV3 vs GT (`n = 32`) | Median **`9.34 cm`** · Mean **`12.11 cm`** · P95 **`33.2 cm`** · Max **`52.6 cm`** |
| Sai số theo trục | Mean `|dx| = 3.88 cm` · Mean `|dy| = 10.92 cm` |
| Phân loại ô `3×3` | **`93.75%`** |
| Bộ lọc TV3 (loại replay / chuyển cảnh) | **`100%` TN (`10/10`)** · `0/8` khung FP là replay/cắt cảnh |

> `4/5` khung sai số lớn nhất lệch theo trục sâu `Y` do nén phối cảnh 1 camera và pha bật nhảy/xoạc chân.

### 2. Tổng hợp động học 4 trận (`tv4_heatmap_eval/outputs/summary_all_matches.csv`)

| Trận | Mẫu hợp lệ | Active (s) | Span (s) | Quãng đường (m) | Tốc độ TB / P95 (m/s) | `ok_pct` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `match2_asia2019` | `10,000` | `599.99` | `923.38` | `1,033.10` | `1.729 / 3.570` | `36.60%` |
| `match_test` | `9,000` | `600.00` | `607.33` | `1,111.11` | `1.854 / 4.115` | `29.75%` |
| `match1_denmark_test` | `3,598` | `239.87` | `895.80` | `329.26` | `1.383 / 3.260` | `26.58%` |
| `match05_denmark_open` | `1,638` | `109.20` | `127.20` | `169.02` | `1.555 / 3.929` | `83.69%` |

- TV1 trên `match2_asia2019`: confidence `97.53%`, `15` điểm, reprojection error `0.708 px` mean (`1.406 px` max), `8/8` kiểm tra BWF đạt.
- Video TV4 (`match2_asia2019`, `match1_denmark_test`): `%` lưới `3×3` chạy real-time, khớp `grid_3x3.csv` (`max_diff = 0.0000%`), `105 s @ 15 fps` (`1260×536`, H.264).
- 2 video `match_test` và `match05_denmark_open` xuất trước bản vá `%` `3×3` real-time (ảnh PNG của cả 4 trận đều đã chuẩn BWF).

### Minh họa đầu ra

| Hiệu chỉnh sân tự động (TV1) | Lưới `3×3` (`match2_asia2019`) | Blind test (`match1_denmark_test`) |
| :---: | :---: | :---: |
| ![TV1 Homography](pipeline_TV1_to_TV3/outputs/match2_asia2019/tv1_calibration/check_homography_match2_asia2019.jpg) | ![Grid 3x3 match2](tv4_heatmap_eval/outputs/match2_asia2019/heatmap_grid_3x3.png) | ![Grid 3x3 match1](tv4_heatmap_eval/outputs/match1_denmark_test/heatmap_grid_3x3.png) |

## Cấu trúc thư mục

- `pipeline_TV1_to_TV3/models/`: `foot_cnn_best.pt` (`1.33 MB`), `near_court_matrix.npz` (`125 KB`)
- `pipeline_TV1_to_TV3/tv1_court/`: lọc khung toàn sân, tách nền 2-pass & homography BWF
- `pipeline_TV1_to_TV3/scripts/`: `FootHeatmapCNN` (`0%` pretrained) & `train_foot_cnn.py`
- `pipeline_TV1_to_TV3/code_tv3/`: chiếu mét BWF, lọc hậu kỳ & xuất `trajectory_tv3_clean.csv`
- `pipeline_TV1_to_TV3/outputs/`: kết quả TV1-TV3 của 4 trận
- `pipeline_TV1_to_TV3/run_tv1_to_tv3.py`, `app_tv1_to_tv3.py`: CLI & giao diện Tkinter
- `tv4_heatmap_eval/src/`: `metrics_3x3.py`, `render_heatmaps.py`, `audit_tv3.py`, `make_demo_video.py`
- `tv4_heatmap_eval/make_v5.py`, `run_tv4_for_match.py`, `eval_accuracy.py`, `label_gt_independent.py`
- `tv4_heatmap_eval/annotations/`, `eval/`, `outputs/`: GT độc lập, báo cáo kiểm chứng & kết quả đầu ra
- `run_all_new_matches.py`: chạy batch video trong thư mục `videos/`
- `MO_APP_VA_TV4.bat`, `THEO_DOI_TV4.ps1`: tiện ích mở nhanh trên Windows (tùy chọn)

## Cài đặt

    python3 -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Cách chạy

1. Chạy TV4 trên CSV đã có sẵn (đặt thêm `TV4_VIDEO_DIR=/duong/dan/raw_videos` nếu video gốc nằm ngoài `videos/`):

       python tv4_heatmap_eval/run_tv4_for_match.py --match-id match1_denmark_test

2. Chạy đánh giá độ chính xác độc lập (blind test):

       python tv4_heatmap_eval/eval_accuracy.py --match-id match1_denmark_test --gt tv4_heatmap_eval/annotations/gt_match1_denmark_test.csv

3. Chạy trọn gói TV1 -> TV4 cho video mới (đặt `.mp4` vào `videos/`):

       python run_all_new_matches.py
