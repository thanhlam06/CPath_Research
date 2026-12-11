# Tái lập & Kiểm chứng Paper 01: Vahadane et al. (IEEE TMI, 2016)

**Bài báo:** *Structure-Preserving Color Normalization and Sparse Stain Separation for Histological Images* (`Foundation Paper/01_Vahadane_2016_Structure_Preserving_Color_Normalization.pdf`)

## Cấu trúc tài liệu theo từng giai đoạn

1. **[Giai đoạn 1 — Bóc tách toán học bằng ma trận tường minh (`STAGE1_TOY_MATRIX_ANALYSIS.md`)](./STAGE1_TOY_MATRIX_ANALYSIS.md)**
   - Script: `stage1_toy_matrix.py`
   - Trình bày chi tiết phép biến đổi Beer-Lambert trên ảnh giả lập $3 \times 4$, đối chiếu SVD vs SNMF (vị trí phần tử âm, độ thưa $\ell_1$), chuẩn hóa SPCN và trực giác tối ưu hóa (Biconvex, LARS-LASSO Cholesky, BCD + Warm Restart).

2. **[Giai đoạn 2 — Tái lặp trên dữ liệu H&E thật (`STAGE2_REAL_MILESTONES_ANALYSIS.md`)](./STAGE2_REAL_MILESTONES_ANALYSIS.md)**
   - Script: `cpath_stain_utils.py`, `stage2_real_milestones.py`
   - Đánh giá 4 mốc: Stain Basis $W$ 3D, Stain Density Map $H$, bảo toàn Lumen & SSIM/Pearson, và lược đồ tăng tốc WSI ($6 \times 6$ grid + element-wise median + Moore-Penrose).

3. **[Giai đoạn 3 — Chứng minh thực nghiệm 4 "Điểm mù" (`STAGE3_STRESS_TESTS_ANALYSIS.md`)](./STAGE3_STRESS_TESTS_ANALYSIS.md)**
   - Script: `stage3_stress_tests.py`
   - Stress-test: quét $\lambda \in [0.001, 1.0]$, patch mất cân bằng mô, nhiễu ngoại lai artifact ($0\%\text{--}55\%$), vi phạm Beer-Lambert trên IHC-DAB, và bảng tổng hợp kỹ thuật.

4. **[Giai đoạn 4 — Đối chiếu sâu: Raw vs Reinhard vs Macenko vs Vahadane (`STAGE4_DEEP_COMPARISON_ANALYSIS.md`)](./STAGE4_DEEP_COMPARISON_ANALYSIS.md)**
   - Script: `stage4_deep_comparison.py`
   - 3 nhánh thực nghiệm: Visual Forensics & Otsu/Nuclei Mask, ResNet50 Embedding Alignment ($N=30$ cặp Scanner A/B + PCA), Stress-test vùng mô khó, và khuyến nghị cho pipeline AI/MIL.
