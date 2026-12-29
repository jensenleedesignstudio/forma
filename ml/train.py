import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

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
# 4. TRAINING LOSS VISUALIZATION
# ============================================================

def plot_training_loss(loss_history: list[float]) -> None:
    """Visualize training loss across optimization iterations."""

    # Generate iteration numbers.
    iteration_numbers = range(1, len(loss_history) + 1)

    # Initialize two side-by-side subplots.
    fig, (linear_ax, log_ax) = plt.subplots(
        1,
        2,
        figsize=(14, 5),
        sharex=True,
    )

    # Plot the same measurements on both axes to compare absolute and relative changes.
    for axis in (linear_ax, log_ax):
        axis.plot(iteration_numbers, loss_history, label="Combined BCE and Dice loss")
        axis.set_xlabel("Training iteration")
        axis.set_ylabel("Loss")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()

    # Matplotlib uses a linear scale by default. Only change the second axis.
    linear_ax.set_title("Training loss (linear scale)")
    if all(loss > 0 for loss in loss_history):
        log_ax.set_yscale("log")
        log_ax.set_title("Training loss (log scale)")
    else:
        # A regular log axis cannot display zero, even for a perfect prediction.
        log_ax.set_yscale("symlog", linthresh=1e-8)
        log_ax.set_title("Training loss (linear near zero, log elsewhere)")

    fig.tight_layout()
    plt.show()


# ============================================================
# 5. TRAINING STATISTICS
# ============================================================

def training_summary(loss_history: list[float]) -> None:
    """Summarize the losses recorded before each optimizer update."""
    if not loss_history:
        print("No training losses recorded.")
        return

    initial_loss = loss_history[0]
    final_loss = loss_history[-1]

    print("\n--- Training Summary ---")
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss: {final_loss:.6f}")
    print(f"Minimum loss: {min(loss_history):.6f}")

    # Percentage formatting converts the fractional change to a percentage.
    if initial_loss != 0:
        reduction = (initial_loss - final_loss) / initial_loss
        print(f"Loss reduction: {reduction:.2%}")
    else:
        print("Loss reduction: undefined (initial loss was zero)")
    print(f"Total iterations: {len(loss_history)}")


# ============================================================
# 6. MAIN TRAINING EXECUTION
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

    # Print the summary before opening the interactive plot window.
    training_summary(loss_history)
    if loss_history:
        plot_training_loss(loss_history)


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
