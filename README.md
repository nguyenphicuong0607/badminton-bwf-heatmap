# Badminton Singles Activity Heatmap (TV1 -> TV2 -> TV3 -> TV4)

- **Video demo (YouTube):** https://youtu.be/453MO3eet74
- **Link dữ liệu (Data):** (https://drive.google.com/file/d/1g9rhnse0buPtlGLXhSEVEMwO9GZZ6oNl/view?usp=sharing)
- **Link nộp báo cáo:** https://docs.google.com/document/d/15BRsoINA0n5nv5NDU9HKvKfZ8BwSKtgv/edit?usp=sharing&ouid=101782195739923253816&rtpof=true&sd=true
# Badminton Singles Activity Heatmap

**Hệ thống phân tích vị trí và vùng hoạt động của vận động viên cầu lông đơn — TV1 → TV2 → TV3 → TV4**

Dự án xử lý video thi đấu để xác định vị trí vận động viên ở nửa sân gần camera, quy đổi tọa độ sang mặt phẳng sân cầu lông chuẩn BWF, sau đó thống kê vùng hoạt động trên lưới chiến thuật `3×3` và tạo bản đồ nhiệt 2D.

## Tổng quan kỹ thuật

| Hạng mục | Thông số |
|---|---|
| Mặt phẳng phân tích | Nửa sân dài `6.70 m`; chiều rộng sân đôi `6.10 m` |
| Vùng sân đơn theo trục X | `0.46 m` đến `5.64 m` |
| Thời lượng phân tích | Tối đa `600 s` đánh cầu thực (`active_play`) theo cấu hình mặc định của TV3 |
| Mô hình TV2 | `FootHeatmapCNN`, huấn luyện từ đầu, **không dùng pretrained weights** |
| Dung lượng artefact | Khoảng `1.45 MiB`: `foot_cnn_best.pt` ≈ `1.33 MiB`, `near_court_matrix.npz` ≈ `125 KiB` |
| Ngân sách dung lượng tham chiếu | Nhỏ hơn `100 MB` |
| Đầu ra chính | Tọa độ theo mét BWF, CSV quỹ đạo, Heatmap 2D, thống kê lưới `3×3` và video minh họa |

### Quy ước hệ tọa độ BWF

- `NET`: `Y = 0 m` — phía trên bản đồ.
- `BASELINE`: `Y = 6.70 m` — phía dưới bản đồ.
- Vùng sân đơn theo trục ngang: `X = 0.46–5.64 m`.
- Đường giữa sân trong nửa sân phân tích kéo dài từ vạch giao cầu ngắn (`Y = 1.98 m`) đến đường biên cuối (`Y = 6.70 m`).

## Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Video thi đấu] --> B[TV1 · Phát hiện và hiệu chỉnh sân]
    B --> C[TV2 · FootHeatmapCNN định vị bàn chân]
    C --> D[TV3 · Chiếu tọa độ sang mặt phẳng BWF và lọc quỹ đạo]
    D --> E[trajectory_tv3_clean.csv]
    E --> F[TV4 · Thống kê lưới 3×3 và động học]
    F --> G[Heatmap 2D · Grid 3×3 · Video]
```

| Khâu | Chức năng | Kết quả chính |
|---|---|---|
| **TV1 – Court calibration** | Lọc khung hình sân, tách nền hai lượt, xác định các mốc đường sân và tính phép biến đổi Homography về mặt phẳng BWF. | Homography, ảnh nền và ảnh kiểm tra hiệu chỉnh sân. |
| **TV2 – Foot localization** | Dùng xử lý ảnh để tạo vùng ROI và hai kênh đầu vào `diff`/`mask`; CNN dự đoán điểm giữa hai bàn chân của vận động viên ở nửa sân gần camera. | Tọa độ điểm chân theo từng frame trong `coords_all.csv`. |
| **TV3 – Projection & trajectory** | Chiếu tọa độ ảnh sang mét BWF; lọc tốc độ hai chiều, xử lý một số điểm nhảy/bật smash, nội suy ngắn, Kalman RTS và loại các đoạn nghỉ/replay theo cấu hình. | `trajectory_tv3_clean.csv` và `trajectory_tv3_stats.json`. |
| **TV4 – Activity analysis** | Tính tỷ lệ thời gian ở từng ô `3×3`, thống kê quãng đường/tốc độ, tạo Heatmap tích lũy, Heatmap suy giảm và video theo dòng thời gian. | `grid_3x3.csv`, ảnh Heatmap và `heatmap_video.mp4`. |

### Mô hình định vị TV2

`FootHeatmapCNN` được huấn luyện từ đầu, không sử dụng trọng số pretrained. Mô hình nhận ảnh ROI hai kênh (`diff` và `mask`) ở kích thước `96×96`, dự đoán Heatmap `48×48`.

Tọa độ nhãn được chuyển thành Gaussian Heatmap mục tiêu; đầu ra được chuyển thành phân phối xác suất và giải mã bằng **Spatial Soft-Argmax**.

Hàm mất mát kết hợp `KL Divergence` và `Smooth L1` để giám sát cả Heatmap lẫn tọa độ.

## Kết quả kiểm chứng

### 1. Blind test – `match1_denmark_test`

Đánh giá độc lập theo `H_gt` gồm 8 điểm hiệu chỉnh sân; sai số đầu-cuối TV3 được đối chiếu trên `n = 32` điểm ghép khớp.

| Chỉ số | Kết quả |
|---|---:|
| TV1: `H_tv1` so với `H_gt` trên lưới vùng sân đơn | Mean **`1.62 cm`** |
| TV3 end-to-end so với GT | Median **`9.34 cm`** · Mean **`12.11 cm`** |
| Phân vị sai số đầu-cuối | P95 **`33.2 cm`** · Max **`52.6 cm`** |
| Sai số tuyệt đối trung bình theo trục | `|dx| = 3.88 cm` · `|dy| = 10.92 cm` |
| Phân loại đúng ô chiến thuật `3×3` | **`93.75%`** (`32` điểm) |
| Bộ lọc TV3 – true negative trên đoạn không thi đấu | **`10/10`** |
| Các frame false positive được giữ lại là replay/chuyển cảnh | `0/8` |

> Trong 5 frame có sai số lớn nhất, 4 frame lệch chủ yếu theo trục sâu `Y`. Đây là giới hạn cần lưu ý của góc nhìn camera đơn: phối cảnh làm nén khoảng cách theo chiều sâu, trong khi tư thế bật nhảy hoặc xoạc chân khiến điểm giữa hai bàn chân khó đại diện hoàn toàn cho vị trí tiếp xúc mặt sân.

### 2. Thống kê động học trên bốn trận chính

Nguồn: `tv4_heatmap_eval/outputs/summary_all_matches.csv`.

`Active` là thời lượng đánh cầu thực; `Span` là khoảng thời gian giữa mẫu hợp lệ đầu và cuối. `ok_pct` là tỷ lệ các dòng có `reason = ok` trong dữ liệu TV3.

| Trận | Mẫu hợp lệ | Active (s) | Span (s) | Quãng đường (m) | Tốc độ TB / P95 (m/s) | `ok_pct` |
|---|---:|---:|---:|---:|---:|---:|
| `match2_asia2019` | 10,000 | 599.99 | 923.38 | 1,033.10 | 1.729 / 3.570 | 36.60% |
| `match_test` | 9,000 | 600.00 | 607.33 | 1,111.11 | 1.854 / 4.115 | 29.75% |
| `match1_denmark_test` | 3,598 | 239.87 | 895.80 | 329.26 | 1.383 / 3.260 | 26.58% |
| `match05_denmark_open` | 1,638 | 109.20 | 127.20 | 169.02 | 1.555 / 3.929 | 83.69% |

**Các kiểm tra bổ sung**

- Với `match2_asia2019`, TV1 đạt confidence `97.53%`, sử dụng `15` điểm; reprojection error trung bình `0.708 px`, lớn nhất `1.406 px`; các kiểm tra hình học BWF đạt `8/8`.
- Với video TV4 của `match2_asia2019` và `match1_denmark_test`, tỷ lệ các ô `3×3` hiển thị khớp với `grid_3x3.csv` (`max_diff = 0.0000%`). Video minh họa có kích thước `1260×536`, tốc độ `15 fps`, codec H.264 và thời lượng `105 s`.
- Ảnh lưới `3×3` theo hệ tọa độ BWF có sẵn cho cả bốn trận trong bảng. Video của `match_test` và `match05_denmark_open` được xuất trước bản cập nhật hiển thị lưới `3×3` theo thời gian thực.

> **Ghi chú về dữ liệu tổng hợp:** File `summary_all_matches.csv` trong gói hiện tại còn có thêm một dòng thử nghiệm `yt_test_8wnX` (không nằm trong bảng bốn trận chính ở trên). Bảng này giữ nguyên phạm vi bốn trận được chọn để báo cáo.

## Hình ảnh đầu ra

### TV1 – Hiệu chỉnh Homography sân BWF

![TV1 court calibration](pipeline_TV1_to_TV3/outputs/match2_asia2019/tv1_calibration/check_homography_match2_asia2019.jpg)

### TV2 – Kiểm tra điểm giữa hai bàn chân

Ảnh QA so sánh điểm CNN dự đoán (dấu sao xanh) với điểm gán nhãn (tam giác vàng) trên các frame blind-test.

![TV2 blind-test foot localization QA](pipeline_TV1_to_TV3/outputs/match1_denmark_test/tv2_intermediate/qa_samples.jpg)

### TV4 – Bản đồ nhiệt và lưới chiến thuật `3×3`

**`match2_asia2019`**

![TV4 3x3 grid match2](tv4_heatmap_eval/outputs/match2_asia2019/heatmap_grid_3x3.png)

**Blind test – `match1_denmark_test`**

![TV4 3x3 grid blind test](tv4_heatmap_eval/outputs/match1_denmark_test/heatmap_grid_3x3.png)

## Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── run_all_new_matches.py
├── MO_APP_VA_TV4.bat
├── THEO_DOI_TV4.ps1
├── videos/
├── pipeline_TV1_to_TV3/
│   ├── tv1_court/
│   ├── scripts/
│   ├── models/
│   ├── code_tv3/
│   ├── outputs/
│   ├── run_tv1_to_tv3.py
│   └── app_tv1_to_tv3.py
└── tv4_heatmap_eval/
    ├── src/
    ├── annotations/
    ├── eval/
    ├── outputs/
    ├── run_tv4_for_match.py
    └── eval_accuracy.py
```

## Cài đặt

Yêu cầu Python và các thư viện trong `requirements.txt`.

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Cài thư viện:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Cách chạy

### 1. Chạy toàn bộ TV1 → TV4 cho video mới

Đặt video vào thư mục `videos/` ở thư mục gốc. Script hỗ trợ các định dạng `.mp4`, `.avi`, `.mov`, `.mkv` và `.webm`.

```bash
python run_all_new_matches.py
```

Trên Windows có thể dùng:

```powershell
py run_all_new_matches.py
```

Một số tùy chọn:

```bash
# Chạy lại các bước kể cả khi đã có output
python run_all_new_matches.py --force

# Bỏ qua TV1–TV3, chỉ chạy TV4 cho các trận đã có CSV
python run_all_new_matches.py --skip-tv3
```

TV3 mặc định ưu tiên gom tối đa `600 s` đánh cầu thực (`active_play`). Có thể chỉnh cấu hình thời lượng trực tiếp bằng các tùy chọn của `pipeline_TV1_to_TV3/run_tv1_to_tv3.py`.

### 2. Chạy riêng TV4 trên CSV TV3 đã có

```bash
python tv4_heatmap_eval/run_tv4_for_match.py --match-id match1_denmark_test
```

Mặc định video TV4 dùng timeline `clock_live`. Muốn dựng timeline chỉ gồm các pha đánh thực, dùng:

```bash
python tv4_heatmap_eval/run_tv4_for_match.py --match-id match1_denmark_test --timeline active
```

Nếu video gốc nằm ngoài các thư mục video mặc định, thiết lập biến môi trường `TV4_VIDEO_DIR` trỏ tới thư mục chứa video trước khi chạy TV4.

### 3. Đánh giá sai số với Ground Truth độc lập

```bash
python tv4_heatmap_eval/eval_accuracy.py \
  --match-id match1_denmark_test \
  --gt tv4_heatmap_eval/annotations/gt_match1_denmark_test.csv
```

## Giới hạn cần lưu ý

- Hệ thống hiện phân tích vận động viên ở **nửa sân gần camera**; chất lượng tọa độ phụ thuộc vào góc quay, mức che khuất và khả năng nhìn thấy bàn chân.
- Camera đơn gây nén phối cảnh theo chiều sâu. Vì vậy sai số theo trục `Y` có thể lớn hơn trục `X`, đặc biệt ở các tư thế bật nhảy hoặc xoạc chân.
- Các chỉ số blind-test nêu trên được tính trên tập kiểm tra và số điểm GT đã ghi rõ; không nên diễn giải thành độ chính xác bảo đảm cho mọi giải đấu, sân đấu hoặc góc camera.
- `max_diff = 0.0000%` là kiểm tra độ khớp giữa số liệu hiển thị và `grid_3x3.csv`, không phải độ chính xác định vị của mô hình.

---

**Project:** Badminton Singles Activity Heatmap  
**Pipeline:** TV1 → TV2 → TV3 → TV4
