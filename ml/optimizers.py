import torch 
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# 1. OPTIMIZATION FUNCTION
# ============================================================

def run_optimizer(
    initial_weight: float,
    target_value: float,
    learning_rate: float,
    iterations: int,
    optimizer_name: str,
) -> tuple[list[float], list[float]]:
    """Optimize a scalar parameter using the selected PyTorch optimizer."""

    # Initialize a learnable scalar weight.
    weight = torch.tensor(
        initial_weight,
        dtype=torch.float64, 
        requires_grad=True
    )

    # ============================================================
    # 2. OPTIMIZER SELECTION
    # ============================================================

    if optimizer_name == "SGD":

        # Initialize standard SGD.
        optimizer = optim.SGD(
            [weight],
            lr=learning_rate,
        )

    elif optimizer_name == "Momentum":

        # Initialize SGD with momentum.
        optimizer = optim.SGD(
            [weight],
            lr=learning_rate,
            momentum=0.9,
        )

    elif optimizer_name == "Adam":

        # Initialize Adam.
        optimizer = optim.Adam(
            [weight],
            lr=learning_rate,
            weight_decay=0.0,
        )

    elif optimizer_name == "AdamW":

        # Initialize AdamW.
        optimizer = optim.AdamW(
            [weight],
            lr=learning_rate,
            weight_decay=0.01,
        )

    else:

        # Raise an exception for unsupported optimizers.
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # Initialize weight and loss history lists.
    weight_history = []
    loss_history = []

    # Perform iterative optimization.
    for _ in range(iterations):

        # Clear gradients from the previous iterations.
        optimizer.zero_grad()

        # Calculate squared loss.
        squared_loss = (weight - target_value) ** 2
        
        # Perform backpropagation.
        squared_loss.backward()

        # Update the learnable parameter.
        optimizer.step()

        # Calculate the updated loss without tracking gradients.
        with torch.no_grad():
            new_loss = (weight - target_value) ** 2

        # Record weight and loss histories
        weight_history.append(weight.item())
        loss_history.append(new_loss.item())

    # Return both histories.
    return weight_history, loss_history

# ============================================================
# 3. OPTIMIZER COMPARISON
# ============================================================

if __name__ == "__main__":

    # Define experimental configuration.
    initial_weight = 3.0
    target_value = 5.0
    learning_rate = 0.1
    iterations = 50

    # Define optimization algorithms.
    optimizer_names = ["SGD", "Momentum", "Adam", "AdamW"]

    # Each history starts after the first update, so the x-axis begins at 1.
    iteration_numbers = range(1, iterations + 1)

    # Create both plots once so all four experiments share the same axes.
    fig, (weight_ax, loss_ax) = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    # Perform an independent experiment for each optimizer.
    for name in optimizer_names:

        # Execute the selected optimization algorithm.
        weights, losses = run_optimizer(
            initial_weight=initial_weight,
            target_value=target_value,
            learning_rate=learning_rate,
            iterations=iterations,
            optimizer_name=name,
        )

        # Plot each run before the next optimizer replaces its histories.
        # A dashed line helps distinguish AdamW where it overlaps Adam.
        style = "--" if name == "AdamW" else "-"
        weight_ax.plot(iteration_numbers, weights, style, label=name)
        loss_ax.plot(iteration_numbers, losses, style, label=name)

        # Display optimization results.
        print(f"\nOptimizer: {name}")
        print(f"Final weight: {weights[-1]:.8f}")
        print(f"Final loss: {losses[-1]:.8e}")

    # ============================================================
    # 4. VISUALIZE OPTIMIZER CONVERGENCE
    # ============================================================

    # The target line makes overshooting and oscillation easy to spot.
    weight_ax.axhline(target_value, color="black", linestyle=":", label="Target")
    weight_ax.set_title("Weight convergence")
    weight_ax.set_ylabel("Weight")

    # A logarithmic scale keeps small positive losses visible near convergence.
    loss_ax.set_title("Loss convergence")
    loss_ax.set_ylabel("Squared loss (log scale)")
    loss_ax.set_yscale("log")

    # Finish both plots after every optimizer has contributed its curves.
    for axis in (weight_ax, loss_ax):
        axis.set_xlabel("Updates completed")
        axis.grid(True, alpha=0.25)
        axis.legend()

    fig.tight_layout()
    plt.show()
