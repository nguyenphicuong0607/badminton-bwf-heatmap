# Pipeline TV1 → TV2 → TV3 (Đầu ra CSV sạch gửi TV4)

Thư mục độc lập, tinh gọn chỉ gồm đúng **3 khâu đầu** của hệ thống (**0% pretrained**, tổng 2 model = `1.46 MB`), nhận 1 video `.mp4` cầu lông bất kỳ và xuất ra **file CSV tọa độ sạch chuẩn BWF** để bàn giao cho **TV4 vẽ Heatmap & phân tích chiến thuật**.

- **TV1 (`tv1_court/` + `models/near_court_matrix.npz`, `127 KB`):** Tự lọc cảnh replay, tách nền 2-pass & dò vạch sân BWF bất biến màu sân (mở model CHỈ ĐỌC).
- **TV2 (`scripts/` + `models/foot_cnn_best.pt`, `1.33 MB`):** Giữ nguyên bản `FootHeatmapCNN` nhận diện bàn chân VĐV gần camera.
- **TV3 (`code_tv3/`):** Tổng hợp đầu ra TV1 + TV2 → chiếu sang mét BWF → hậu kỳ 6 tầng (lọc biên/vận tốc 2 chiều, sửa bật nhảy Smash, nội suy, Kalman RTS Jacobian, lọc giờ nghỉ/replay, chốt đúng **10 phút đánh cầu thực = 600s**) → xuất **`trajectory_tv3_clean.csv`** + **`trajectory_tv3_stats.json`** gửi TV4.

---

## Cài thư viện (1 lần)
```powershell
pip install -r requirements.txt
```

## Cách chạy

### Cách 1: Giao diện 1-click (Windows)
Nháy đúp **`CHAY_TV1_DEN_TV3.bat`** → chọn file `.mp4` → bấm **"▶ CHẠY TV1 → TV2 → TV3 (XUẤT CSV CHO TV4)"**.

### Cách 2: 1 lệnh Terminal
```powershell
# Mặc định chốt đúng 10 phút đánh cầu thực (600s) trong cả video:
py run_tv1_to_tv3.py --video "duong\dan\video.mp4"

# Hoặc giữ trọn bộ toàn thời lượng video:
py run_tv1_to_tv3.py --video "duong\dan\video.mp4" --target-minutes 0
```

## Đầu ra bàn giao TV4 (`outputs/<video_id>/`)
- **`trajectory_tv3_clean.csv`** — File CSV chính gửi TV4 (xem chi tiết 7 cột & code mẫu đọc trong [BAN_GIAO_CHO_TV4.md](BAN_GIAO_CHO_TV4.md)).
- **`trajectory_tv3_stats.json`** — Metadata lọc của TV3.
- `tv1_calibration/check_homography_<video_id>.jpg` — Ảnh kiểm chứng 20 điểm vạch sân BWF của TV1.
- `tv2_intermediate/` — Dữ liệu trung gian `coords_all.csv` của TV2.
