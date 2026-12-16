# So sánh với paper tham chiếu

## 1. Paper

Quyen, Thuy, Pham, Tung, Vo. *Three-phase learning framework for first-trimester fetal echocardiography plan classification via knowledge distillation and CBAM-enhanced DenseNet*. Biomedical Signal Processing and Control 126 (2026) 110959. doi: 10.1016/j.bspc.2026.110959

## 2. Thiết lập

| | Paper | Của mình |
|---|---|---|
| Mô hình | DenseNet-201 + 3 CBAM | ConvNeXt-Tiny, 3 exit + gate |
| Distillation | KD qua 3 phase (ảnh X sign rõ → biến dạng → toàn bộ) | Self-KD, Exit 3 dạy Exit 1 và 2 |
| Loss | 0.4 focal + 0.6 distillation | Focal + KD (logit, feature) + gate loss |
| Ảnh vào | 224×224, chỉ nửa Doppler | 224×320, cả hai nửa |
| Epoch | 10 + 10 + 20 | 40 |
| Batch | 32 | 16 |
| LR / weight decay | 1e-4 / 0.05 | 1e-4 / 0.05 |
| Scheduler | ReduceLROnPlateau (0.5, patience 3) | Cosine |
| Số lần chạy | 5 seed | 5 seed (42, 100, 2024, 777, 999) |
| Train / valid / test | 3989 / 1352 / 1379 | 3989 / 1352 / 1379 |

Số ảnh từng lớp ở cả ba tập trùng với Table 1 của paper. Tập test: Aorta 133, Flows 219, Other 689, V sign 259, X sign 79.

Paper không báo cáo số tham số, FLOPs, độ trễ hay kết quả trên thiết bị biên.

## 3. Kết quả chính (test, mean ± std, 5 lần chạy)

| Chỉ số | Paper (Table 4) | Của mình (Exit 3) | Chênh (điểm %) | p (Welch) |
|---|---|---|---|---|
| Accuracy | 94.6 ± 0.8 | 94.55 ± 0.74 | −0.05 | 0.92 |
| Macro F1 | 92.1 ± 1.3 | 91.14 ± 1.46 | −0.96 | 0.30 |
| Macro Precision | 90.8 ± 1.8 | 90.02 ± 1.37 | −0.78 | 0.46 |
| Macro Recall | 93.8 ± 0.8 | 92.86 ± 1.43 | −0.94 | 0.24 |

p > 0.05: chưa đủ bằng chứng là hai bên khác nhau. Với 5 lần chạy, điều này không chứng minh hai bên bằng nhau.

Run tốt nhất: của mình (seed 777) 95.58% accuracy, 93.08% Macro F1; paper (Table 2) 94% accuracy, 93% Macro F1. **Mốc 93% là của run tốt nhất. Khi so trung bình, dùng 92.1%.**

## 4. Từng lớp (%, mean ± std)

| Lớp | Precision: paper | Precision: mình | Chênh | Recall: paper | Recall: mình | Chênh |
|---|---|---|---|---|---|---|
| Aorta | 83.30 ± 5.22 | 85.93 ± 2.25 | +2.6 | 90.83 ± 1.87 | 84.81 ± 7.00 | **−6.0** |
| Flows | 99.46 ± 0.66 | 99.63 ± 0.38 | +0.2 | 99.54 ± 0.29 | 98.90 ± 0.89 | −0.6 |
| Other | 97.60 ± 0.46 | 97.41 ± 0.54 | −0.2 | 93.99 ± 1.44 | 94.80 ± 0.89 | +0.8 |
| V sign | 95.72 ± 1.38 | 97.14 ± 0.78 | +1.4 | 96.29 ± 0.31 | 96.91 ± 0.00 | +0.6 |
| X sign | 77.91 ± 4.12 | 69.98 ± 6.86 | **−7.9** | 88.61 ± 2.26 | 88.86 ± 3.40 | +0.3 |

## 5. Các mô hình khác trong paper (Table 4)

| Mô hình | Accuracy | Macro F1 | Macro P | Macro R |
|---|---|---|---|---|
| **Paper (đề xuất)** | .946 ± .008 | .921 ± .013 | .908 ± .018 | .938 ± .008 |
| DenseNet-201 | .938 ± .007 | .912 ± .011 | .893 ± .015 | .936 ± .008 |
| **Của mình (Exit 3)** | .946 ± .007 | .911 ± .015 | .900 ± .014 | .929 ± .014 |
| RDNet | .931 ± .007 | .904 ± .007 | .883 ± .012 | .932 ± .008 |
| InceptionNeXt | .933 ± .013 | .901 ± .022 | .887 ± .022 | .926 ± .015 |
| EfficientNet | .939 ± .009 | .900 ± .018 | .887 ± .018 | .918 ± .013 |
| VGG16 | .924 ± .006 | .898 ± .007 | .881 ± .011 | .929 ± .003 |
| MedViTv2-Small | .933 ± .013 | .898 ± .022 | .888 ± .026 | .910 ± .017 |
| MobileNetV4 | .929 ± .009 | .891 ± .013 | .877 ± .012 | .909 ± .014 |
| MobileNetV3 | .924 ± .004 | .882 ± .008 | .869 ± .006 | .901 ± .013 |
| DeiT-Tiny | .902 ± .009 | .861 ± .012 | .841 ± .012 | .890 ± .010 |
| GhostNetV3 | .907 ± .013 | .857 ± .018 | .843 ± .021 | .875 ± .018 |

## 6. Thoát sớm (paper không có)

Test, mean ± std, 5 seed:

| Cách chạy | Accuracy | Macro F1 | % dừng ở Exit 1 / 2 / 3 | Chi phí tương đối |
|---|---|---|---|---|
| Luôn Exit 1 | 92.50 ± 0.65 | 87.99 ± 1.53 | 100 / 0 / 0 | 0.250 |
| Luôn Exit 2 | 93.95 ± 0.58 | 90.15 ± 1.37 | 0 / 100 / 0 | 0.550 |
| Luôn Exit 3 | 94.55 ± 0.73 | 91.14 ± 1.46 | 0 / 0 / 100 | 1.000 |
| Gate, ngưỡng 0.5 | 93.84 ± 0.64 | 90.04 ± 1.42 | Exit 3 = 0 | 0.403 |
| **Entropy, ngưỡng chọn trên valid** | **94.33 ± 0.58** | **90.87 ± 1.02** | 88.0 / 8.5 / 3.5 | **0.302 ± 0.020** |

Ngưỡng entropy chọn riêng từng seed trên valid (Macro F1 giảm tối đa 0.5 điểm so với Exit 3): seed 42 = 0.5, 100 = 0.3, 2024 = 0.7, 777 = 0.7, 999 = 0.4.

So với paper (Welch): accuracy p = 0.56, Macro F1 p = 0.14.

Chi phí tính theo hệ số trong config (Exit 1 = 0.25, Exit 2 = 0.55), không phải thời gian đo. Tính theo MAC của backbone (0.343 / 0.566 / 1) thì chi phí là khoảng 0.385.

Độ trễ đo trên Jetson Nano (TensorRT FP16, ảnh 224×224): Exit 1 48.2 ms, Exit 2 63.3 ms, Exit 3 90.0 ms. Ghép với tỉ lệ dừng ở trên: khoảng 51 ms/ảnh (ước tính, chưa đo thật).

Ảnh đi tiếp từ Exit 2 xuống Exit 3 (test):

| Seed | Exit 3 sửa đúng | Exit 3 làm sai | Cả hai cùng sai |
|---|---|---|---|
| 42 | 13 | 1 | 71 |
| 100 | 14 | 4 | 72 |
| 2024 | 8 | 3 | 86 |
| 777 | 18 | 7 | 54 |
| 999 | 11 | 8 | 70 |

## 7. Lưu ý khi viết bài

- Ảnh vào khác nhau (cả hai nửa so với chỉ nửa Doppler), nên chênh lệch không chỉ do kiến trúc.
- Chưa đo DenseNet-201 trên cùng thiết bị, nên chưa thể nói mô hình của mình nhanh hơn hay nhẹ hơn paper.
- Paper nói chia theo bệnh nhân, nhưng trong bộ dữ liệu có ảnh trùng hệt giữa các tập: test–train 8, test–valid 10, train–valid 26.
- Độ trễ khi thoát sớm theo entropy là ước tính, cần đo thật trên Jetson Nano.
- Chưa có thí nghiệm đối chứng (tắt KD, chỉ một exit), nên chưa thể nói KD hay cấu trúc 3 exit làm tăng kết quả.
