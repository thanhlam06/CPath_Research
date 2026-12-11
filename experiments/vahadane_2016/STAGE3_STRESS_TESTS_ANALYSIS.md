# GIAI ĐOẠN 3: Chứng minh thực nghiệm 4 "Điểm mù" (Empirical Stress-Tests)

- **Mã nguồn:** `stage3_stress_tests.py`

## 1. Nhạy cảm với siêu tham số $\lambda \in \{0.001, 0.01, 0.1, 0.5, 1.0\}$
- Biểu đồ: `figures/stage3_test1_lambda_sweep.png`

| $\lambda$ | `rRMSE(W)` | `RelRecErr` | `SSIM_rec` | `Zero(H)` | `Zero(E)` | $E^{\text{RM}}$ ($99\%$) |
|---|---|---|---|---|---|---|
| `0.001` | `0.2662` | `0.0609` | `0.9621` | `8.6%` | **`0.3%`** | `1.263` |
| `0.01` | `0.1497` | `0.0636` | `0.9594` | `24.3%` | `4.3%` | `1.031` |
| `0.1` (chuẩn) | `0.0000` | `0.1252` | `0.9368` | `56.4%` | `44.3%` | `0.806` |
| **`0.5` (ngưỡng gãy)** | `0.0397` | **`0.4490`** | **`0.7760`** | `78.1%` | **`75.6%`** | **`0.466`** |
| `1.0` | `0.2731` | **`0.6861`** | **`0.6067`** | `90.2%` | **`88.2%`** | `1.025` |

- $\lambda \le 0.01$ làm mất tính thưa của kênh E (`0.3%–4.3%`). **Ngưỡng gãy tại $\lambda \ge 0.5$**: `RelRecErr` tăng vọt lên `44.9%–68.6%`, `SSIM` tụt xuống `0.776–0.607` (over-sparsification xóa chi tiết mô đệm).

## 2. Patch mất cân bằng mô (Tissue-imbalanced)
- Biểu đồ: `figures/stage3_test2_imbalanced_patches.png`
- **96% nền trắng + 4% mô:** `rRMSE(W) = 0.2925`, góc lệch **H = $11.67^\circ$**, **E = $20.76^\circ$**.
- **100% nhân dày đặc (thiếu mô đệm):** `rRMSE(W) = 0.2782`, góc lệch **H = $5.54^\circ$**, **E = $21.99^\circ$**.

## 3. Nhiễu ngoại lai trên WSI (Marker pen + Tissue fold)
- Biểu đồ: `figures/stage3_test3_artifact_breakdown.png`

| Tỷ lệ Artifact | `rRMSE(W_art, W_clean)` (Median) | `RelErr(H^RM)` ($99\%$) | $H^{\text{RM}}$ (`[H, E]`) |
|---|---|---|---|
| `0%` | `0.0000` | `0.0000` | `[3.058, 1.651]` |
| **`5%`** | `0.0038` | **`2.1069`** | **`[10.379, 1.656]`** |
| `15%` | `0.0038` | `2.1069` | `[10.379, 1.639]` |
| `30%` | `0.0145` | `1.9665` | `[9.892, 1.634]` |
| **`45%` (gãy Median)** | **`0.1847`** | `1.3230` | `[7.607, 2.311]` |
| `55%` | **`0.3258`** | `2.0671` | `[9.739, 4.289]` |

- **Element-wise median ($W_{\text{WSI}}$)** chịu được tới **$30\%$** nhiễu và gãy tại **$30\% \to 45\%$**.
- **Phân vị $99\%$ ($H^{\text{RM}}$)** sụp đổ **ngay tại $5\%$ nhiễu** (`RelErr = 210.7%`), làm bạc màu toàn slide khi thiếu bước Artifact QC.

## 4. Vi phạm định luật Beer-Lambert (IHC-DAB & đa thuốc nhuộm)
- Biểu đồ: `figures/stage3_test4_ihc_dab_violation.png`
- Trên ảnh `immunohistochemistry()` (H&DAB): sai số OD trung bình mỗi pixel (với $\lambda=0.1$) tăng **+24.6%** so với H&E (`0.1064` vs `0.0854`), vùng DAB đậm ($52.2\%$ ảnh) đạt `0.1074`.
- Khi kiểm tra chiếu tuyến tính hạng 2 thuần ($r=2$, không $\ell_1$): phân vị $99\%$ phần dư OD của IHC-DAB (`0.3189`) cao hơn H&E (`0.2993`) do tán xạ ánh sáng; khi có thêm chất nhuộm thứ 3 (H&E + DAB), `RelRecErr` tăng vọt **+49%** (`0.0955` $\to$ `0.1423`).

## 5. Bảng tổng hợp kỹ thuật

| Thành phần toán / kỹ thuật | Vai trò trong WSI | Điểm mạnh đã chứng minh | Điều kiện sụp đổ (Failure mode) |
|---|---|---|---|
| **Beer-Lambert OD** | Tuyến tính hóa RGB thành tổ hợp các chất hấp thụ | Đưa lumen về $\approx \mathbf{0}$, tách màu & mật độ | Chất nhuộm tán xạ (IHC-DAB) hoặc $> r$ chất màu (`RelErr` $+49\%$) |
| **Non-negativity & $\ell_1$ Sparsity** | Ép mỗi pixel chỉ thuộc tối đa 1 cấu trúc sinh học | `0%` giá trị âm, giảm `corr(H,E)` từ `0.3206` xuống `-0.0362` | $\lambda \le 0.01$ mất tách kênh; $\lambda \ge 0.5$ gây over-sparsification (`RelRecErr = 44.9%–68.6%`) |
| **LARS-LASSO + BCD Warm Restart** | Giải tối ưu biconvex cho $H$ và $W$ | Ổn định khi H & E tương quan cao, không cần learning rate | Chạy trực tiếp trên WSI gigapixel chậm (`154.5s`) |
| **Smart $6 \times 6$ Grid + Median** | Ước lượng $W_{\text{WSI}}$ toàn cục không tốn RAM | Tăng tốc **`44.52×`** (`rRMSE = 0.0042`), chịu tới **$30\%$** nhiễu | $> 30\%\text{--}45\%$ nhiễu (`rRMSE` lên `0.1847–0.3258`) hoặc bỏ sót vùng IHC hiếm |
| **Moore-Penrose Pseudoinverse** | Tách kênh nhanh cho toàn WSI | Song song hóa theo tile, $O(N)$ | $W$ ước lượng từ patch mất cân bằng mô làm lệch góc tới **$22^\circ$** |
| **SPCN Scaling ($H^{\text{RM}}$ $99\%$)** | Đồng bộ thang mật độ sang ảnh đích | Giữ lumen trắng tinh khiết (`dist = 1.53`), `SSIM_Gray = 0.9667` | Sụp đổ ngay tại **$\ge 5\%$ artifact** ($H^{\text{RM}}$ vọt $3.4\times$, bạc màu slide) |
