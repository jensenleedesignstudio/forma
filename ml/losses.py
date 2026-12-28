import torch
import torch.nn as nn


# ============================================================
# 1. BINARY CROSS-ENTROPY LOSS
# ============================================================

def calculate_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Calculate binary cross-entropy using raw logits."""

    # Initialize the BCEWithLogitsLoss function.
    bce_loss_fn = nn.BCEWithLogitsLoss()

    # Calculate the loss using logits and targets.
    loss = bce_loss_fn(logits, targets)

    # Return the resulting loss tensor.
    return loss

# ============================================================
# 2. SOFT DICE LOSS
# ============================================================

class DiceLoss(nn.Module):
    """Calculate differentiable Dice Loss for binary segmentation."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()

        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:

        # Convert raw logits into probabilities.
        probs = torch.sigmoid(logits)

        # Calculate the intersection.
        intersection = torch.sum(probs * targets)

        # Calculate the sum of predicted probabilities.
        pred_sum = torch.sum(probs)

        # Calculate the sum of ground-truth pixels.
        target_sum = torch.sum(targets)

        # Calculate the Dice coefficient.
        dice_coeff = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)

        # Return Dice Loss.
        return 1.0 - dice_coeff

# ============================================================
# 3. COMBINED BCE AND DICE LOSS
# ============================================================

class CombinedLoss(nn.Module):
    """Combine Binary Cross-Entropy and Soft Dice Loss."""

    def __init__(self) -> None:
        super().__init__()

        # Initialize BCEWithLogitsLoss.
        self.bce_loss_fn = nn.BCEWithLogitsLoss()

        # Initialize DiceLoss.
        self.dice_loss_fn = DiceLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:

        # Calculate BCE Loss.
        bce_loss = self.bce_loss_fn(logits, targets)

        # Calculate Dice Loss.
        dice_loss = self.dice_loss_fn(logits, targets)

        # Return the equally weighted combined loss.
        return (bce_loss + dice_loss) * 0.5

# ============================================================
# 4. LOSS FUNCTION TESTING
# ============================================================

if __name__ == "__main__":

    # Simulated prediction logits.
    logits = torch.tensor([
        [[[2.0, -1.0],
          [0.5, -2.0]]]
    ], dtype=torch.float32)

    # Ground-truth binary segmentation mask.
    targets = torch.tensor([
        [[[1.0, 0.0],
          [1.0, 0.0]]]
    ], dtype=torch.float32)

    # Initialize loss functions.
    dice_loss = DiceLoss()
    combined_loss = CombinedLoss()

    # Calculate individual losses.
    bce = calculate_bce_loss(logits, targets)
    dice = dice_loss(logits, targets)
    combined = combined_loss(logits, targets)

    # Display results.
    print(f"BCE Loss: {bce.item():.6f}")
    print(f"Dice Loss: {dice.item():.6f}")
    print(f"Combined Loss: {combined.item():.6f}")