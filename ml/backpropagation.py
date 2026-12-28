import matplotlib.pyplot as plt
import torch


# ============================================================
# 1. RUN ONE GRADIENT DESCENT EXPERIMENT
# ============================================================

def gradient_descent(
    initial_weight: float,
    target_value: float,
    learning_rate: float,
    iterations: int,
) -> tuple[list[float], list[float]]:
    """Return the weight and squared loss after each update."""

    # Each call starts with an independent scalar and empty histories.
    weight = torch.tensor(initial_weight, dtype=torch.float64, requires_grad=True)
    weight_history = []
    loss_history = []

    for _ in range(iterations):
        # Forward pass: measure the squared distance from the target.
        loss = (weight - target_value) ** 2

        # Backpropagation stores the derivative in weight.grad.
        loss.backward()

        # Update the weight and measure the new loss without tracking gradients.
        with torch.no_grad():
            weight -= learning_rate * weight.grad
            new_loss = (weight - target_value) ** 2

        # Save matching numerical snapshots and clear the gradient for next time.
        weight_history.append(weight.item())
        loss_history.append(new_loss.item())
        weight.grad.zero_()

    return weight_history, loss_history


# ============================================================
# 2. COMPARE LEARNING RATES
# ============================================================

def main() -> None:
    """Compare six learning rates from the same starting point."""
    initial_weight = 3.0
    target_value = 5.0
    iterations = 50
    learning_rates = [0.01, 0.1, 0.5, 0.9, 1.0, 1.1]

    # Include the starting point at update zero for visual comparison.
    steps = range(iterations + 1)
    initial_loss = (initial_weight - target_value) ** 2

    # Give the divergent weight its own scale so the other curves stay visible.
    fig = plt.figure(figsize=(11, 8), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    weights_ax = fig.add_subplot(grid[0, :2])
    divergent_ax = fig.add_subplot(grid[0, 2])
    loss_ax = fig.add_subplot(grid[1, :])

    print(f"{'Learning rate':>13} {'Final weight':>16} {'Final loss':>16}")
    for index, rate in enumerate(learning_rates):
        weights, losses = gradient_descent(
            initial_weight, target_value, rate, iterations
        )
        print(f"{rate:13g} {weights[-1]:16.8f} {losses[-1]:16.6e}")

        # Use matching colours for the same experiment across both plots.
        color = f"C{index}"
        label = f"lr = {rate}"
        # For this quadratic, rates above 1 amplify the error at each step.
        axis = divergent_ax if rate > 1 else weights_ax
        axis.plot(steps, [initial_weight, *weights], color=color, label=label)

        # Rates 0.1 and 0.9 have identical squared errors. Show both line styles.
        style = "--" if rate == 0.9 else "-"
        loss_ax.plot(steps, [initial_loss, *losses], style, color=color, label=label)

    # ========================================================
    # 3. LABEL AND DISPLAY THE COMPARISON
    # ========================================================

    weights_ax.set_title("Weight updates near the target")
    divergent_ax.set_title("Diverging weight")
    for axis in (weights_ax, divergent_ax):
        axis.axhline(target_value, color="black", linestyle=":", label="Target")
        axis.set_ylabel("Weight")
        axis.legend(fontsize=8, ncol=2)

    # A linear region near zero keeps exact zero visible alongside very large losses.
    loss_ax.set_yscale("symlog", linthresh=1e-10)
    loss_ax.set_title("Squared loss across all six learning rates")
    loss_ax.set_ylabel("Squared loss")
    loss_ax.legend(ncol=3, fontsize=8)

    for axis in (weights_ax, divergent_ax, loss_ax):
        axis.set_xlabel("Updates completed")
        axis.grid(alpha=0.25)

    plt.show()


if __name__ == "__main__":
    main()
