# GIAI ĐOẠN 4: Đối chiếu sâu 4 cấu hình (Raw vs Reinhard vs Macenko vs Vahadane)

- **Mã nguồn:** `stage4_deep_comparison.py`
- **Hình ảnh:** `figures/stage4/`

## Nhánh 1: Visual Forensics & Tiền xử lý hình thái (`source1.png`)
- `figures/stage4/branch1_diff_maps.png`, `branch1_zoom_crops.png`, `branch1_he_joint_density.png`, `branch1_morphological_masks.png`

| Phương pháp | Lumen FP Rate | Tissue IoU | Tissue Dice | Nuclei IoU | Nuclei Dice |
|---|---|---|---|---|---|
| **Raw** | `0.00%` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Reinhard** | `0.00%` | `0.9709` | `0.9852` | `0.8683` | `0.9295` |
| **Macenko** | `0.00%` | `0.8696` | `0.9302` | `0.9718` | `0.9857` |
| **Vahadane** | `0.00%` | `0.9282` | `0.9628` | **`0.9813`** | **`0.9906`** |

## Nhánh 2: Embedding Alignment (ResNet50, $N = 30$ cặp Scanner A vs B)
- `figures/stage4/branch2_pca_alignment.png`

| Phương pháp | Runtime / patch | $d_{\text{intra}}$ ($\downarrow$) | $d_{\text{inter}}$ | Alignment Ratio ($\uparrow$) |
|---|---|---|---|---|
| **Raw** | `0.24 ms` | `0.0379` | `0.3730` | `9.84` |
| **Reinhard** | `6.48 ms` | **`0.0299`** | `0.3924` | **`13.13`** |
| **Macenko** | `16.95 ms` | `0.0694` | `0.3420` | `4.93` |
| **Vahadane** | `225.00 ms` | `0.0313` | `0.3313` | `10.58` |

## Nhánh 3: Stress-Test trên vùng mô khó & nhiều nhiễu
- `figures/stage4/branch3_hard_stress_tests.png`

| Kịch bản | Raw Drift | Reinhard Drift | Macenko Drift | Vahadane Drift | Ghi chú định lượng |
|---|---|---|---|---|---|
| **>75% Lumen** | `0.4816` | `0.5463` | `0.5102` | **`0.4698`** | `LumenDist`: Reinhard = `142.04`, Vahadane = `0.00` |
| **Nhuộm nhạt (50% OD)** | `0.0757` | `0.1193` | `0.0497` | **`0.0094`** | Vahadane giảm drift 5.3× vs Macenko |
| **10% Artifact (fold + mực)** | **`0.0875`** | `0.1880` | `0.2735` | `0.2568` | `CleanRegionMAE`: Reinhard = `9.68`, Macenko = `36.85`, Vahadane = `38.55` |

## Bảng tổng hợp cuối cùng & Khuyến nghị cho Pipeline AI/MIL

| Method | Runtime/patch | Lumen FP | $d_{\text{intra}}$ ($\downarrow$) | Align Ratio ($\uparrow$) | Avg Hard Drift ($\downarrow$) | Kết luận khi nào nên dùng |
|---|---|---|---|---|---|---|
| **Raw** | `0.24 ms` | `0.00%` | `0.0379` | `9.84` | **`0.2149`** | Dùng với Foundation Model + Stain Augmentation hoặc patch chưa qua QC |
| **Reinhard** | `6.48 ms` | `0.00%` | **`0.0299`** | **`13.13`** | `0.2845` | Chỉ dùng khi tỷ lệ mô/lumen đồng đều; tránh dùng trên WSI nhiều tuyến trắng |
| **Macenko** | `16.95 ms` | `0.00%` | `0.0694` | `4.93` | `0.2778` | Dùng khi ước lượng $W_{\text{WSI}}$ toàn slide sạch để tiết kiệm ~13× thời gian |
| **Vahadane** | `225.00 ms` | `0.00%` | `0.0313` | `10.58` | `0.2454` | Dùng khi cần tách nhân (`IoU=0.9813`), ảnh nhạt (`0.0094`), hoặc lumen rộng (cần Artifact QC trước) |

**Kết luận quyết định:** Không chạy Vahadane `225 ms/patch` từng patch lẻ; hãy dùng **Artifact QC $\rightarrow$ Vahadane $6 \times 6$ tính $W_{\text{WSI}}$ 1 lần/slide + Moore-Penrose** (`3.47s`/slide). Sự đánh đổi tốc độ của Vahadane là **không cần thiết** so với Macenko khi dữ liệu đã sạch, có $W_{\text{WSI}}$ toàn cục và bài toán chỉ là phân loại MIL 10x–20x không cần tách nhân 40x.
