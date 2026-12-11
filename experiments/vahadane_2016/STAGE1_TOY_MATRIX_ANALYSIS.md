# GIAI ĐOẠN 1: Bóc tách toán học bằng ma trận tường minh (Toy Matrix Walkthrough)

- **Mã nguồn:** `stage1_toy_matrix.py`

## 1. Ảnh giả lập $I \in \mathbb{R}^{3 \times 4}$ & Biến đổi Beer-Lambert

Khởi tạo 4 pixel đại diện: **[1] Nhân tím đậm**, **[2] Mô đệm hồng**, **[3] Vùng giao thoa (stain leakage)**, **[4] Nền trắng lumen**:

$$I = \begin{bmatrix} 45 & 225 & 115 & 253 \\ 22 & 145 & 65 & 252 \\ 105 & 195 & 145 & 254 \end{bmatrix} \xrightarrow{V = -\ln(I/255)} V = \begin{bmatrix} 1.7346 & 0.1252 & 0.7963 & 0.0079 \\ 2.4502 & 0.5645 & 1.3669 & 0.0118 \\ 0.8873 & 0.2683 & 0.5645 & 0.0039 \end{bmatrix}$$

- **Tại sao nền trắng biến thành $\approx \mathbf{0}$?** Khi $I_{c,4} \to I_0 = 255$ (không hấp thụ ánh sáng), $I_{c,4}/255 \to 1 \Rightarrow -\ln(1) = 0$. Chuẩn $\ell_2$ cột 4 chỉ còn $\|V_{:,4}\|_2 = 0.0147$ (so với $3.1305$ ở cột nhân).

## 2. So sánh phân rã Macenko (SVD) vs Vahadane (SNMF, $\lambda = 0.1$)

### Macenko (SVD, quantile $10\%\text{--}90\%$)
$$W_{\text{SVD}} = \begin{bmatrix} 0.5385 & 0.2568 \\ 0.7897 & 0.8720 \\ 0.2940 & 0.4166 \end{bmatrix}, \quad H_{\text{SVD}} = W_{\text{SVD}}^+ V = \begin{bmatrix} 3.3193 & \mathbf{-0.1214} & 1.2680 & 0.0149 \\ \mathbf{-0.1996} & 0.7514 & 0.4278 & \mathbf{-0.0002} \end{bmatrix}$$
- **Vị trí phần tử âm:** `(0, 1) = -0.1214`, `(1, 0) = -0.1996`, `(1, 3) = -0.0002`. Mật độ âm vô lý về mặt vật lý vì thuốc nhuộm chỉ hấp thụ, không phát sáng.
- Sai số tái tạo SVD: $\|V - W_{\text{SVD}}H_{\text{SVD}}\|_F = 0.0202$.

### Vahadane (SNMF, $W, H \ge 0$, $\lambda = 0.1$)
$$W_{\text{SNMF}} = \begin{bmatrix} 0.5526 & 0.2216 \\ 0.7827 & 0.8755 \\ 0.2862 & 0.4295 \end{bmatrix}, \quad H_{\text{SNMF}} = \begin{bmatrix} 3.0278 & \mathbf{0} & 1.2031 & \mathbf{0} \\ \mathbf{0} & 0.5329 & 0.3959 & \mathbf{0} \end{bmatrix}$$
- **0 phần tử âm**, **50.0% độ thưa** (4/8 phần tử bằng $0$ chính xác): triệt tiêu hoàn toàn nhiễu âm ở nhân, mô đệm và đưa lumen về $[0, 0]^T$, trong khi vẫn giữ đồng thời H và E tại pixel giao thoa (cột 3).

## 3. Chuẩn hóa màu SPCN với $W_t$ giả lập ($H_t^{\text{RM}} = [1.80, 1.20]^T$)

- $H_s^{\text{RM}} = \text{percentile}_{99}(H_{\text{SNMF}}) = [2.9730,\; 0.5288]^T$
- $H_s^{\text{norm}} = (H_{\text{SNMF}} / H_s^{\text{RM}}) \odot H_t^{\text{RM}}$
- Tái tạo $I_s^{\text{norm}} = 255 \exp(-W_t H_s^{\text{norm}})$:
$$I_s^{\text{norm}} = \begin{bmatrix} 82 & 188 & 130 & \mathbf{255} \\ 68 & 88 & 68 & \mathbf{255} \\ 144 & 157 & 142 & \mathbf{255} \end{bmatrix}$$
Cột 4 (lumen) giữ nguyên trắng tuyệt đối `(255, 255, 255)`.

## 4. Trực giác về Tối ưu hóa (Optimization Intuition)

1. **Tại sao không lồi đồng thời (jointly non-convex) nhưng lồi từng phần (biconvex)?**
   Tích $WH$ chứa số hạng song tuyến tính $w_{ik}h_{kj}$ nên hàm mục tiêu không lồi theo biến gộp $(W, H)$. Tuy nhiên:
   - Cố định $W$: $\min_{H \ge 0} \frac{1}{2}\|V - WH\|_F^2 + \lambda\|H\|_1$ là bài toán bình phương tối thiểu + $\ell_1$ trên miền lồi $\rightarrow$ **lồi chặt** theo $H$.
   - Cố định $H$: $\min_{W \ge 0} \frac{1}{2}\|V - WH\|_F^2$ là bài toán bình phương tối thiểu không âm $\rightarrow$ **lồi** theo $W$.
2. **Tại sao LARS-LASSO (Cholesky) nhanh và ổn định hơn Coordinate Descent ở bước tìm $H$?**
   Hai cột H (tím) và E (hồng) trong $W$ có tương quan rất cao. Coordinate Descent cập nhật từng tọa độ sẽ bị zig-zag dọc theo thung lũng hẹp. LARS-LASSO di chuyển theo đường phân giác góc giữa các biến hoạt động và cập nhật $(W_A^T W_A)^{-1}$ bằng phân rã Cholesky trong tối đa $r=2$ bước, không cần ngưỡng dừng tùy ý.
3. **Tại sao Block-Coordinate Descent (BCD) + Warm Restart tối ưu cho bước tìm $W$?**
   BCD cập nhật từng cột $W_{:,j}$ bằng nghiệm đóng chiếu lên $\mathbb{R}_{\ge 0}^3$ rồi chuẩn hóa $\|W_{:,j}\|_2 = 1$, không cần chỉnh learning rate như Gradient Descent. Warm Restart tái sử dụng $W^{(t-1)}$ làm điểm khởi đầu nên hội tụ chỉ sau vài lượt quét.
