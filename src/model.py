"""MultiExitConvNeXt: ConvNeXt-Tiny với 3 exit và gate học được."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


# =============================================================================
# 1. MODULE GATING HỌC ĐƯỢC (Difficulty-Aware Gate)
# Nhận đặc trưng ảnh + Prediction Entropy -> Dự đoán xác suất thoát sớm h_k(x)
# =============================================================================
class DifficultyGate(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Đầu vào là [vector đặc trưng, giá trị entropy H(p)] -> in_features + 1
        self.gate = nn.Sequential(
            nn.Linear(in_features + 1, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid() # Trả về xác suất thoát h_k trong khoảng (0, 1)
        )

    def forward(self, feat, logits):
        # Tính Prediction Entropy H(p(y|x)) theo công thức bài báo
        probs = F.softmax(logits.detach(), dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1, keepdim=True)

        # Nối đặc trưng hình thái (morphology) với entropy
        gate_input = torch.cat([feat, entropy], dim=-1)
        halt_prob = self.gate(gate_input) # Shape: [B, 1]
        return halt_prob


# =============================================================================
# 2. EXIT HEAD CẢI TIẾN (Trả về Logits + Feature đã chiếu sang 768 để làm Feature KD)
# =============================================================================
class ExitHead(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, num_classes=5, dropout_p=0.3, teacher_dim=768):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU()
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(hidden_channels, num_classes)

        # Lớp chiếu nhẹ để đồng bộ số chiều với Exit 3 (768) khi tính L_KD^feature
        self.feat_proj = nn.Linear(hidden_channels, teacher_dim)

    def forward(self, x):
        x = self.conv(x)
        feat = self.pool(x).flatten(1)       # [B, hidden_channels]
        logits = self.fc(self.dropout(feat)) # [B, num_classes]
        feat_768 = self.feat_proj(feat)      # [B, 768] để so với Exit 3
        return logits, feat, feat_768


# =============================================================================
# 3. MÔ HÌNH DYNAMIC MULTI-EXIT CONVNEXT
# =============================================================================
class MultiExitConvNeXt(nn.Module):
    def __init__(self, num_classes=5, dropout_p=0.3, pretrained=True):
        super().__init__()

        backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        features = backbone.features

        # 1. Rã mô hình thành 3 khúc hợp lý để tách rõ Latency (T1 << T2 << T3)
        self.part1 = features[:4]                       # Hết Stage 2 (192 ch)
        self.part2_a = nn.Sequential(
            features[4],                                # Downsample sang Stage 3
            features[5][:4]                             # Chỉ lấy 4/9 block đầu của Stage 3
        )
        self.part2_b = features[5][4:]                  # 5/9 block sau của Stage 3
        self.part3 = features[6:8]                      # Stage 4 (768 ch)

        # 2. Lắp các Exit Heads
        self.exit1 = ExitHead(192, hidden_channels=64, num_classes=num_classes, dropout_p=dropout_p)
        self.exit2 = ExitHead(384, hidden_channels=64, num_classes=num_classes, dropout_p=dropout_p)

        # Exit 3 (Main Head) giữ nguyên 768 chiều để bảo toàn Recall cho X sign
        self.avgpool = backbone.avgpool
        self.exit3_norm = nn.Sequential(
            backbone.classifier[0],                     # LayerNorm2d
            backbone.classifier[1]                      # Flatten -> [B, 768]
        )
        self.exit3_fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(768, num_classes)
        )

        # 3. Lắp Learnable Gates cho Exit 1 và Exit 2
        self.gate1 = DifficultyGate(in_features=64)
        self.gate2 = DifficultyGate(in_features=64)

    def forward(self, x):
        # --- EXIT 1 ---
        x = self.part1(x)
        y1, f1_raw, f1_proj = self.exit1(x)
        h1 = self.gate1(f1_raw, y1) # Xác suất muốn thoát ở Exit 1

        # --- EXIT 2 ---
        x = self.part2_a(x)
        y2, f2_raw, f2_proj = self.exit2(x)
        h2 = self.gate2(f2_raw, y2) # Xác suất muốn thoát ở Exit 2 (nếu chưa thoát ở 1)

        # --- EXIT 3 (Final) ---
        x = self.part2_b(x)
        x = self.part3(x)
        x = self.avgpool(x)
        f3 = self.exit3_norm(x)     # [B, 768] - Dùng làm feature chuẩn cho Feature KD
        y3 = self.exit3_fc(f3)

        # Tính xác suất chọn từng Exit p_k(x) sao cho p1 + p2 + p3 = 1 (khả vi)
        p1 = h1
        p2 = (1.0 - h1) * h2
        p3 = (1.0 - h1) * (1.0 - h2)
        exit_probs = torch.cat([p1, p2, p3], dim=-1) # Shape: [B, 3]

        return {
            "logits": (y1, y2, y3),
            "features": (f1_proj, f2_proj, f3),
            "exit_probs": exit_probs
        }

    @torch.inference_mode()
    def forward_inference(self, x, threshold=0.5):
        """
        Suy luận thoát sớm thực tế (hỗ trợ cả batch_size=1 cho luồng video real-time
        và batch_size > 1 khi đánh giá tập test).
        """
        B = x.size(0)
        device = x.device
        num_classes = self.exit3_fc[-1].out_features

        final_logits = torch.zeros(B, num_classes, device=device, dtype=x.dtype)
        exit_taken = torch.full((B,), 3, dtype=torch.long, device=device)

        # --- CHẶNG 1: EXIT 1 ---
        feat1_map = self.part1(x)
        y1, f1_raw, _ = self.exit1(feat1_map)
        h1 = self.gate1(f1_raw, y1).squeeze(-1) # [B]

        mask1 = h1 >= threshold
        if mask1.any():
            final_logits[mask1] = y1[mask1]
            exit_taken[mask1] = 1

        # Chỉ giữ lại các mẫu chưa thoát để chạy tiếp Chặng 2
        rem1 = ~mask1
        if not rem1.any():
            return final_logits, exit_taken

        # --- CHẶNG 2: EXIT 2 ---
        feat2_map = self.part2_a(feat1_map[rem1])
        y2, f2_raw, _ = self.exit2(feat2_map)
        h2 = self.gate2(f2_raw, y2).squeeze(-1)

        mask2 = h2 >= threshold
        rem1_indices = torch.where(rem1)[0]
        if mask2.any():
            idx2 = rem1_indices[mask2]
            final_logits[idx2] = y2[mask2]
            exit_taken[idx2] = 2

        # Chỉ giữ lại các mẫu khó nhất để chạy nốt Chặng 3
        rem2 = ~mask2
        if not rem2.any():
            return final_logits, exit_taken

        # --- CHẶNG 3: EXIT 3 ---
        idx3 = rem1_indices[rem2]
        feat3_map = self.part2_b(feat2_map[rem2])
        feat3_map = self.part3(feat3_map)
        f3 = self.exit3_norm(self.avgpool(feat3_map))
        y3 = self.exit3_fc(f3)

        final_logits[idx3] = y3
        return final_logits, exit_taken
