"""Focal Loss và loss tổng (phân loại + logit KD + feature KD + gate)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets, reduction=None):
        red = reduction if reduction is not None else self.reduction

        # Tính CE không trọng số trước để giữ nguyên xác suất thật pt
        ce_unweighted = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_unweighted)
        focal_term = (1.0 - pt) ** self.gamma

        # Nhân trọng số lớp alpha_t sau khi đã có pt
        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            loss = alpha_t * focal_term * ce_unweighted
        else:
            loss = focal_term * ce_unweighted

        if red == 'mean':
            return loss.mean()
        elif red == 'sum':
            return loss.sum()
        return loss


class MultiExit_SelfKDLoss(nn.Module):
    def __init__(
        self,
        base_criterion,
        T=3.0,
        max_lambda_kd=0.5,
        lambda_feat=0.2,
        max_beta_cost=0.3,
        exit_weights=(0.2, 0.3, 1.0),
        exit_costs=(0.25, 0.55, 1.0)
    ):
        """
        Args:
            base_criterion: nn.CrossEntropyLoss (có thể chứa class weight cho dữ liệu mất cân bằng)
            T: Nhiệt độ làm mềm phân phối Soft-labels
            max_lambda_kd: Trọng số tối đa cho Logit Self-KD
            lambda_feat: Trọng số cho Feature Self-KD (đồng bộ f1_proj, f2_proj với f3)
            max_beta_cost: Hệ số phạt chi phí tính toán điều khiển tỷ lệ thoát sớm của Gate
            exit_weights: Trọng số huấn luyện bộ phân loại (w1, w2, w3)
            exit_costs: Chi phí FLOPs tương đối chuẩn hóa của từng Exit (C1, C2, C3)
        """
        super().__init__()
        self.base_criterion = base_criterion
        self.T = T
        self.max_lambda_kd = max_lambda_kd
        self.lambda_feat = lambda_feat
        self.max_beta_cost = max_beta_cost

        self.current_lambda_kd = 0.0
        self.current_beta_cost = 0.0

        self.w1, self.w2, self.w3 = exit_weights
        self.register_buffer("exit_costs", torch.tensor(exit_costs, dtype=torch.float32))
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def update_schedules(self, epoch, total_epochs, warmup_epochs=5):
        """
        Gọi ở đầu mỗi epoch: làm ấm tuyến tính cho cả trọng số chưng cất KD
        và hệ số phạt chi phí tính toán của Gate.
        """
        if epoch < warmup_epochs:
            ratio = 0.0
        else:
            denom = max(1, total_epochs - warmup_epochs)
            ratio = min(1.0, max(0.0, (epoch - warmup_epochs) / denom))

        self.current_lambda_kd = self.max_lambda_kd * ratio
        self.current_beta_cost = self.max_beta_cost * ratio

    def _per_sample_ce(self, logits, targets):
        """Loss từng mẫu [B]. Hỗ trợ cả nn.CrossEntropyLoss lẫn FocalLoss (reduction='none')."""
        if isinstance(self.base_criterion, nn.CrossEntropyLoss):
            return F.cross_entropy(
                logits, targets,
                weight=self.base_criterion.weight,
                reduction='none',
                label_smoothing=self.base_criterion.label_smoothing
            )
        # FocalLoss (hoặc criterion tự viết có tham số reduction)
        return self.base_criterion(logits, targets, reduction='none')

    def forward(self, outputs, targets):
        y1, y2, y3 = outputs["logits"]
        f1_proj, f2_proj, f3 = outputs["features"]
        exit_probs = outputs["exit_probs"]  # [B, 3]

        # 1. Tính Cross-Entropy từng mẫu [B] để phục vụ cả Classifier lẫn Gate
        ce1_vec = self._per_sample_ce(y1, targets)
        ce2_vec = self._per_sample_ce(y2, targets)
        ce3_vec = self._per_sample_ce(y3, targets)

        loss3 = ce3_vec.mean()

        # 2. Logit Self-KD (Exit 3 làm Teacher)
        soft_teacher = F.softmax(y3.detach() / self.T, dim=-1)

        loss1_kd = self.kl_div(F.log_softmax(y1 / self.T, dim=-1), soft_teacher) * (self.T ** 2)
        loss2_kd = self.kl_div(F.log_softmax(y2 / self.T, dim=-1), soft_teacher) * (self.T ** 2)

        loss1 = ce1_vec.mean() + self.current_lambda_kd * loss1_kd
        loss2 = ce2_vec.mean() + self.current_lambda_kd * loss2_kd

        cls_total_loss = (self.w1 * loss1) + (self.w2 * loss2) + (self.w3 * loss3)

        # 3. Feature Self-KD (Cosine Distance giữa f1_proj, f2_proj với f3)
        loss_feat_kd = torch.tensor(0.0, device=y3.device)
        if f1_proj is not None and f2_proj is not None:
            f3_target = f3.detach()
            loss_f1 = (1.0 - F.cosine_similarity(f1_proj, f3_target, dim=-1)).mean()
            loss_f2 = (1.0 - F.cosine_similarity(f2_proj, f3_target, dim=-1)).mean()
            loss_feat_kd = 0.5 * (loss_f1 + loss_f2)

        # 4. DifficultyGate Loss (Kỳ vọng sai số từng mẫu + Phạt chi phí FLOPs)
        per_sample_risks = torch.stack([ce1_vec, ce2_vec, ce3_vec], dim=-1).detach()  # [B, 3]
        expected_risk = torch.sum(exit_probs * per_sample_risks, dim=-1).mean()
        expected_cost = torch.sum(exit_probs * self.exit_costs.to(y3.device), dim=-1).mean()
        loss_gate = expected_risk + self.current_beta_cost * expected_cost
        if self.w1 == 0 and self.w2 == 0:
            # Đối chứng một exit: bỏ gate, nếu không gradient của gate vẫn truyền về backbone
            loss_gate = loss_gate * 0.0

        # 5. Tổng hợp Loss
        total_loss = (
            cls_total_loss
            + (self.current_lambda_kd * self.lambda_feat * loss_feat_kd)
            + loss_gate
        )

        metrics = {
            "total": total_loss.item(),
            "exit1": loss1.item(),
            "exit2": loss2.item(),
            "exit3": loss3.item(),
            "feat_kd": loss_feat_kd.item(),
            "gate": loss_gate.item(),
            "avg_p1": exit_probs[:, 0].mean().item(),
            "avg_p2": exit_probs[:, 1].mean().item(),
            "avg_p3": exit_probs[:, 2].mean().item(),
        }
        return total_loss, metrics
