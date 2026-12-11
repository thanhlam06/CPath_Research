# GIAI ĐOẠN 2: Tái lặp trên dữ liệu H&E thật theo từng mốc

- **Mã nguồn:** `cpath_stain_utils.py`, `stage2_real_milestones.py`
- **Dữ liệu:** `source1.png` ($896 \times 768$), `target1.png` ($300 \times 300$), `source.tiff` ($1663 \times 1663$, 2,765,569 pixel) từ kho mã nguồn chính thức của Vahadane.

## Mốc 1: Stain Basis $W$ trong không gian OD 3D

- Biểu đồ: `figures/stage2_moc1_3d_basis.png`
- Độ lệch góc giữa $W_{\text{SVD}}$ và $W_{\text{SNMF}}$: **H = $5.26^\circ$**, **E = $6.59^\circ$**, **`rRMSE(W_svd, W_snmf) = 0.1040`**.
- **Ý nghĩa trên WSI:** SVD bám theo 2 tia biên cực trị ($1\%\text{--}99\%$), trong khi SNMF nhờ ràng buộc $\ell_1$ kéo hai vector cơ sở về tâm cụm mật độ thực tế của nhân (Effective H) và mô đệm (Effective E), giảm nhiễu từ vùng *stain leakage*.

## Mốc 2: Stain Density Map $H$ (Tách kênh H và E)

- Biểu đồ: `figures/stage2_moc2_stain_separation.png`
- **Macenko (SVD):** `$4.10\%$` phần tử âm trong $H$; tương quan chéo $\text{corr}(H_H, H_E) = \mathbf{0.3206}$.
- **Vahadane (SNMF):** `$0\%$` phần tử âm, độ thưa `$50.35\%$` ($H = 0$); tương quan với Macenko đạt $r_H = 0.9946$, $r_E = 0.9337$; tương quan chéo giảm còn **$-0.0362$**.
- **Ý nghĩa trên WSI:** Kênh H và kênh E gần như tách rời hoàn toàn về mặt thống kê, giúp các tác vụ hậu kỳ (tách nhân tế bào hoặc định lượng mô đệm) không bị nhiễu chéo.

## Mốc 3: Ảnh chuẩn hóa SPCN & Bảo toàn Lumen

- Biểu đồ: `figures/stage2_moc3_normalization_hist.png`
- Vùng nền trắng lumen chiếm **`42.43%`** diện tích `source1.png`:

| Phương pháp | Lumen Mean RGB | Khoảng cách tới `(255,255,255)` | SSIM (RGB) | SSIM (Gray) | Pearson RGB |
|---|---|---|---|---|---|
| **Source gốc** | `[249.9, 247.3, 250.7]` | `10.22` | `1.0000` | `1.0000` | `1.0000` |
| **Reinhard (2001)** | `[233.7, 171.0, 181.3]` | **`113.77`** (nhuộm hồng giả) | `0.8655` | `0.9307` | `0.9872` |
| **Macenko (2009)** | `[251.7, 241.7, 246.4]` | `16.17` | `0.8780` | `0.9698` | `0.9680` |
| **Vahadane SPCN** | **`[254.7, 253.7, 254.2]`** | **`1.53`** (trắng tinh khiết) | `0.8606` | `0.9667` | `0.9702` |

- **Ý nghĩa trên WSI:** Reinhard làm nhuộm màu giả lên lumen (`dist = 113.77`), dễ gây lỗi cho Tissue Masking / MIL. SPCN bảo toàn cấu trúc (`SSIM_Gray = 0.9667`) và giữ nguyên nền trắng (`dist = 1.53`).

## Mốc 4: Kỹ thuật tăng tốc WSI ($6 \times 6$ Grid + Element-wise Median + Moore-Penrose)

- Thử nghiệm trên `source.tiff` ($1663 \times 1663 = 2,765,569$ pixel):
  - **Direct Full-WSI SNMF:** `154.50 giây`
  - **Fast $6 \times 6$ Grid + Moore-Penrose:** `3.47 giây` (lấy mẫu 36, giữ 36 patch không trắng)
  - **Tăng tốc:** **`44.52×`** | **`rRMSE(W_fast, W_slow) = 0.0042`** | Độ lệch góc: **H = $0.26^\circ$**, **E = $0.21^\circ$**.
- **Ý nghĩa trên WSI:** Cho phép xử lý slide gigapixel trong vài giây với sai số ước lượng $W$ dưới $0.5\%$.
