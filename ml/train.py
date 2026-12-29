import torch
import torch.nn as nn
import torch.optim as optim

# Support standalone execution and package imports.
if __package__:
    from .unet import UNet
    from .losses import CombinedLoss
else:
    from unet import UNet
    from losses import CombinedLoss


# ============================================================
# 1. TRAINING CONFIGURATION
# ============================================================

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
ITERATIONS = 100
IMAGE_SIZE = 128


# ============================================================
# 2. SYNTHETIC TRAINING DATA
# ============================================================

def generate_training_data() -> tuple[torch.Tensor, torch.Tensor]:
    """Generate one RGB floor plan and its binary wall mask in NCHW format."""

    # Start with background pixels (0). Mark both arms of the L-shaped wall (1).
    # The last two indices select rows and columns. Slice endpoints are exclusive.
    masks = torch.zeros(1, 1, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
    masks[:, :, 20:100, 30:35] = 1.0   # Vertical wall
    masks[:, :, 95:100, 30:105] = 1.0  # Horizontal wall

    # Invert the mask for black walls on white, then copy it into R, G and B.
    # Deriving the image from the mask keeps their wall coordinates aligned.
    images = (1.0 - masks).repeat(1, 3, 1, 1)
    return images, masks


# ============================================================
# 3. SINGLE TRAINING STEP
# ============================================================

def train_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
) -> float:
    """Update the model once and return the loss measured before the update."""

    # Use batch statistics in BatchNorm and clear the previous gradients.
    model.train()
    optimizer.zero_grad()

    # CombinedLoss handles sigmoid internally, so pass it the raw logits.
    logits = model(images)
    loss = criterion(logits, masks)

    # Backpropagation computes gradients. AdamW uses them to update the weights.
    loss.backward()
    optimizer.step()

    # A Python float lets us track progress without retaining the computation graph.
    return loss.item()


# ============================================================
# 4. MAIN TRAINING EXECUTION
# ============================================================

def main() -> None:
    """Check whether the U-Net can learn a single synthetic example."""
    # Use a repeatable starting point for this small experiment.
    torch.manual_seed(42)
    model = UNet().to(DEVICE)
    criterion = CombinedLoss()

    # Create AdamW once so its moving averages persist across updates.
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Reuse the same image and mask for every iteration to test overfitting.
    images, masks = generate_training_data()
    print(f"Training device: {DEVICE}")
    print(f"Image shape: {images.shape}")
    print(f"Mask shape: {masks.shape}")

    loss_history = []
    for iteration in range(1, ITERATIONS + 1):
        loss = train_step(model, images, masks, criterion, optimizer)
        loss_history.append(loss)
        print(f"Iteration: {iteration:03d} | Loss: {loss:.6f}")

    print(f"First and last training losses: {loss_history[0]:.6f} -> {loss_history[-1]:.6f}")


# ============================================================
# 5. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
