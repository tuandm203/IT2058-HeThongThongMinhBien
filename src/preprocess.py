"""Tiền xử lý ảnh siêu âm: che UI, cắt ROI Doppler và augmentation."""
import random

import cv2
import numpy as np


def _expand_range(low, high, min_size, limit):
    """Nới đoạn [low, high) quanh tâm cho đủ min_size, vẫn nằm trong [0, limit)."""
    if high - low >= min_size:
        return low, high
    low = (low + high - min_size) // 2
    low = max(0, min(low, limit - min_size))
    return low, min(limit, low + min_size)


def _zoom_to_canvas(roi, canvas_h, canvas_w):
    """Phóng ROI to nhất có thể trong khung canvas, giữ tỉ lệ, đặt giữa nền đen."""
    roi_h, roi_w = roi.shape[:2]
    scale = min(canvas_h / roi_h, canvas_w / roi_w)
    new_h = min(canvas_h, round(roi_h * scale))
    new_w = min(canvas_w, round(roi_w * scale))

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=roi.dtype)
    top, left = (canvas_h - new_h) // 2, (canvas_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(
        roi, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    return canvas


def preprocess_ultrasound_image(image_path,
                                top_left_h_ratio=0.40,
                                top_left_w_ratio=0.08,
                                pad_x=50,
                                pad_y=50,
                                max_noise_dist=120,
                                is_training=False,    # BẬT/TẮT Augmentation
                                zoom_roi=False,       # Phóng to ROI ở nửa phải
                                min_roi_size=200):
    """
    Tiền xử lý ảnh siêu âm thai nhi có tích hợp Data Augmentation cho tập Train:
    - is_training=True: Áp dụng Lật ngang, Xoay (±15 độ), Chỉnh bão hòa (±20%).
    - is_training=False: Chỉ cắt ROI bình thường (Dùng cho Test/Validation).
    - zoom_roi=True: Phóng ROI Doppler to hết nửa phải; nửa trái giữ nguyên để có bối cảnh.
      min_roi_size (pixel) là cạnh ROI nhỏ nhất, tránh phóng quá mức khi vùng màu rất nhỏ.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Không thể đọc file: {image_path}")

    H, W, C = img.shape
    mid_x = W // 2

    # =========================================================================
    # 1. NỬA TRÁI: CHE CỘT THANG MÀU GÓC TRÊN TRÁI
    # =========================================================================
    left_img = img[:, :mid_x].copy()
    mask_h = int(H * top_left_h_ratio)
    mask_w = int(mid_x * top_left_w_ratio)
    left_img[0:mask_h, 0:mask_w] = 0

    # =========================================================================
    # 2. NỬA PHẢI: BẮT MÀU DOPPLER (ĐỎ + XANH DƯƠNG)
    # =========================================================================
    right_raw = img[:, mid_x:].copy()
    hsv_right = cv2.cvtColor(right_raw, cv2.COLOR_BGR2HSV)

    # Dải màu Doppler Đỏ & Xanh dương
    lower_red1, upper_red1 = np.array([0, 40, 40]), np.array([15, 255, 255])
    lower_red2, upper_red2 = np.array([155, 40, 40]), np.array([180, 255, 255])
    lower_blue, upper_blue = np.array([85, 40, 40]), np.array([140, 255, 255])

    mask_r1 = cv2.inRange(hsv_right, lower_red1, upper_red1)
    mask_r2 = cv2.inRange(hsv_right, lower_red2, upper_red2)
    mask_b  = cv2.inRange(hsv_right, lower_blue, upper_blue)
    doppler_mask = mask_r1 | mask_r2 | mask_b

    # Lọc bỏ rác UI ngoài lề trên Mask
    doppler_mask[:int(H * 0.10), :] = 0
    doppler_mask[:, int(mid_x * 0.82):] = 0
    doppler_mask[int(H * 0.70):, :int(mid_x * 0.38)] = 0

    contours, _ = cv2.findContours(doppler_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 15]

    right_processed = np.zeros_like(right_raw)

    # =========================================================================
    # 3. LỌC ĐỐM NHIỄU XA & MỞ RỘNG TỪ MÉP MÀU CHUẨN
    # =========================================================================
    if valid_contours:
        main_contour = max(valid_contours, key=cv2.contourArea)
        M = cv2.moments(main_contour)
        if M["m00"] > 0:
            cx_main = int(M["m10"] / M["m00"])
            cy_main = int(M["m01"] / M["m00"])
        else:
            pts_m = main_contour[:, 0, :]
            cx_main, cy_main = int(np.mean(pts_m[:, 0])), int(np.mean(pts_m[:, 1]))

        clean_color_contours = []
        for c in valid_contours:
            pts_c = c[:, 0, :]
            mc_x, mc_y = np.mean(pts_c[:, 0]), np.mean(pts_c[:, 1])
            dist = np.sqrt((mc_x - cx_main)**2 + (mc_y - cy_main)**2)

            if dist <= max_noise_dist:
                clean_color_contours.append(c)

        if not clean_color_contours:
            clean_color_contours = [main_contour]

        all_clean_pts = np.vstack([c[:, 0, :] for c in clean_color_contours])
        color_x_min = np.min(all_clean_pts[:, 0])
        color_x_max = np.max(all_clean_pts[:, 0])
        color_y_min = np.min(all_clean_pts[:, 1])
        color_y_max = np.max(all_clean_pts[:, 1])

        x_min = max(0, color_x_min - pad_x)
        x_max = min(mid_x, color_x_max + pad_x)
        y_min = max(0, color_y_min - pad_y)
        y_max = min(H, color_y_max + pad_y)

    else:
        center_x, center_y = mid_x // 2, H // 2
        x_min, x_max = max(0, center_x - 120), min(mid_x, center_x + 120)
        y_min, y_max = max(0, center_y - 120), min(H, center_y + 120)

    if zoom_roi:
        x_min, x_max = _expand_range(x_min, x_max, min_roi_size, mid_x)
        y_min, y_max = _expand_range(y_min, y_max, min_roi_size, H)

    right_processed[y_min:y_max, x_min:x_max] = right_raw[y_min:y_max, x_min:x_max]

    # =========================================================================
    # 3b. BÔI ĐEN DẢI UI (làm TRƯỚC augmentation)
    #     Vùng đen sẽ lật/xoay cùng với ảnh. Nếu bôi sau khi lật thì tọa độ cố định
    #     sẽ xóa nhầm nội dung thật và để sót UI ở phía bên kia.
    # =========================================================================
    right_processed[:int(H * 0.35), int(mid_x * 0.88):] = 0
    right_processed[int(H * 0.70):, :int(mid_x * 0.38)] = 0

    # =========================================================================
    # 3c. PHÓNG TO ROI (làm SAU khi bôi đen UI, vì UI nằm ở tọa độ cố định của ảnh gốc)
    # =========================================================================
    if zoom_roi:
        right_processed = _zoom_to_canvas(
            right_processed[y_min:y_max, x_min:x_max], *right_processed.shape[:2]
        )

    # =========================================================================
    # 4. DATA AUGMENTATION (Đồng bộ Lật/Xoay cho CẢ 2 NỬA)
    # =========================================================================
    if is_training:
        # A. Lật ngang ngẫu nhiên (Áp dụng cho cả 2)
        if random.random() < 0.5:
            left_img = cv2.flip(left_img, 1)
            right_processed = cv2.flip(right_processed, 1)

        # B. Xoay ngẫu nhiên từ -15 đến 15 độ (Cùng 1 góc cho cả 2)
        angle = random.uniform(-15, 15)
        center = (mid_x // 2, H // 2)
        M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Xoay đồng thời cả nửa trái và nửa phải
        left_img = cv2.warpAffine(left_img, M_rot, (mid_x, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
        right_processed = cv2.warpAffine(right_processed, M_rot, (mid_x, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

        # C. Thay đổi độ bão hòa màu (Chỉ cần áp dụng cho nửa phải chứa Doppler)
        sat_factor = random.uniform(0.8, 1.2)
        hsv_aug = cv2.cvtColor(right_processed, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv_aug[:, :, 1] = np.clip(hsv_aug[:, :, 1] * sat_factor, 0, 255)
        right_processed = cv2.cvtColor(hsv_aug.astype(np.uint8), cv2.COLOR_HSV2BGR)


    final_img_bgr = np.hstack((left_img, right_processed))
    return final_img_bgr
