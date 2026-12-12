# Tối ưu hóa Multi-Exit ConvNeXt cho phân loại siêu âm tim thai quý 1 trên thiết bị Edge

## 1. Bối cảnh và động lực

- Siêu âm tim thai quý 1 (11–14 tuần) hỗ trợ tầm soát sớm dị tật tim bẩm sinh.
- Thách thức:
  - Tim thai rất nhỏ, chỉ vài milimet.
  - Nhiễu hạt (speckle noise) và UI artifacts.
  - Mô hình AI truyền thống khó triển khai tại tuyến dưới.
- Khoảng trống nghiên cứu:
  - USF-MAE ưu tiên độ chính xác trên GPU máy chủ.
  - Chưa chú trọng suy luận thời gian thực trên thiết bị hạn chế tài nguyên.
- Mục tiêu: cân bằng **độ chính xác – độ trễ – năng lượng** trên thiết bị biên như NVIDIA Jetson Nano.

## 2. Phương pháp và kỹ thuật

### Tiền xử lý DRAS và trích xuất ROI

- Mask vùng thông số UI.
- Phát hiện vùng Color Doppler bằng không gian HSV.
- Loại bỏ đốm màu cách cụm tim chính hơn 120 pixel.
- Padding 50 × 50 pixel để giữ ngữ cảnh B-mode.

### Mạng Multi-Exit

- Tích hợp classifier phụ ở các stage sớm.
- Mẫu dễ: thoát sớm, giảm tính toán.
- Mẫu khó: tiếp tục đến các tầng sâu hơn.

### Tối ưu mất cân bằng dữ liệu

- Focal Loss α-balanced.
- Kết hợp class weights.
- Tập trung vào lớp khó như **X sign**, giảm ảnh hưởng của lớp **Other**.

### Self-Knowledge Distillation

- Exit 3 đóng vai trò Teacher.
- Exit 1 và Exit 2 là Students.
- Soft-label giúp giảm overfitting và cải thiện các exit sớm.

## 3. Kiến trúc hệ thống

- Backbone: **ConvNeXt-Tiny**.
- Luồng xử lý tổng quát:
  - Input `224 × 224 × 3`.
  - Stem: Conv2d `4 × 4`, stride 4 → giảm kích thước ảnh.
  - Stage 1 → Downsampling → Stage 2.
  - Downsampling → Stage 3 → Downsampling → Stage 4.
- Mỗi **ConvNeXt Block** gồm:
  - Depthwise Conv2d `7 × 7`.
  - LayerNorm.
  - Pointwise MLP: mở rộng kênh `4×` rồi chiếu về số kênh ban đầu.
  - GELU, residual connection và layer scale.
- Các stage của ConvNeXt-Tiny:
  - Stage 1: 96 channels, 3 blocks.
  - Stage 2: 192 channels, 3 blocks.
  - Stage 3: 384 channels, 9 blocks.
  - Stage 4: 768 channels, 3 blocks.
- **Exit 1 – Stage 2:** 192 channels, đặc trưng mức thấp, độ trễ thấp.
- **Exit 2 – Stage 3:** 384 channels, cân bằng tốc độ và độ chính xác.
- **Exit 3 – Stage 4:** 768 channels, đặc trưng ngữ nghĩa sâu.
- Downsampling giữa các stage dùng LayerNorm và Conv2d stride 2.
- ExitHead:
  - AdaptiveAvgPool2d
  - LayerNorm
  - Dropout 0.3
  - Linear classifier
- Gating theo entropy:
  - `H(y) = -Σ pᵢ log(pᵢ)`
  - Entropy dưới ngưỡng → early stopping.

## 4. Dữ liệu, thực nghiệm và đánh giá

- Bộ dữ liệu: **First-Trimester Fetal Echocardiography**.
- 6.720 ảnh, 5 lớp:
  - Aorta
  - Flows
  - Other
  - V sign
  - X sign
- Patient-Level Split:
  - Train: 50% — 3.989 ảnh
  - Validation: 25% — 1.352 ảnh
  - Test: 25% — 1.379 ảnh
- Kết quả:
  - Accuracy Exit 2/3: **92,6%–92,89%**.
  - USF-MAE: **90,57%**.
  - Self-KD + Dropout 0.3 giúp hạn chế overfitting.

## 5. Hướng phát triển và triển khai

- Tối ưu mô hình bằng **NVIDIA TensorRT**.
- Triển khai thử nghiệm trên **NVIDIA Jetson Nano**.
- Demo gating theo thời gian thực:
  - Theo dõi exit mà mỗi ảnh sử dụng.
  - Đo FPS.
  - Đo công suất (Watt).
  - Đánh giá trade-off giữa latency và accuracy.
