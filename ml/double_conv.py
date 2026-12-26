import torch
import torch.nn as nn


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Use Apple's GPU acceleration if available, otherwise use the CPU.
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Define the number of images processed simultaneously.
BATCH_SIZE = 4

# Define the spatial dimensions of each image.
IMAGE_SIZE = 512

# Define the input and output feature channels.
IN_CHANNELS = 3
OUT_CHANNELS = 16


# ============================================================
# 2. DOUBLE CONVOLUTION BLOCK
# ============================================================

class DoubleConv(nn.Module):
    """
    Apply two consecutive convolutional operations, each followed
    by Batch Normalization and ReLU activation.

    This block preserves spatial dimensions while transforming
    the number of feature channels.

    Architecture:
        Conv2d -> BatchNorm2d -> ReLU
        Conv2d -> BatchNorm2d -> ReLU
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialize the convolutional block and register its layers."""

        # Initialize the parent nn.Module class.
        # This enables parameter tracking, device management
        # and model state management.
        super().__init__()

        # Create a sequential container that automatically passes
        # each layer's output into the following layer.
        self.layers = nn.Sequential(

            # ------------------------------------------------
            # First convolution
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=in_channels,    # Input feature channels.
                out_channels=out_channels,  # Number of learned filters.
                kernel_size=3,              # 3 x 3 spatial kernel.
                stride=1,                   # Move one pixel per step.
                padding=1,                  # Preserve height and width.
                bias=False,                 # BatchNorm provides a shift.
            ),

            # Normalize each output channel independently.
            # During training, statistics are calculated across
            # the batch, height and width dimensions.
            nn.BatchNorm2d(
                num_features=out_channels,
            ),

            # Introduce nonlinearity by replacing negative
            # activation values with zero.
            nn.ReLU(),

            # ------------------------------------------------
            # Second convolution
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=out_channels,   # Receive previous feature maps.
                out_channels=out_channels,  # Maintain channel count.
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),

            # Normalize the second convolution's output.
            # This layer maintains its own independent parameters
            # and running statistics.
            nn.BatchNorm2d(
                num_features=out_channels,
            ),

            # Apply a second nonlinear activation function.
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform forward propagation through the convolutional block.

        Input shape:
            [batch_size, in_channels, height, width]

        Output shape:
            [batch_size, out_channels, height, width]
        """

        # Execute all layers in their defined sequential order.
        return self.layers(x)


# ============================================================
# 3. TENSOR INSPECTION
# ============================================================

def inspect_tensor(tensor: torch.Tensor) -> None:
    """Display tensor dimensions, statistical properties and memory size."""

    # Calculate the total number of elements in the tensor.
    total_elements = tensor.numel()

    # Determine how many bytes each numerical element occupies.
    bytes_per_element = tensor.element_size()

    # Calculate the tensor's logical data size in bytes.
    memory_bytes = total_elements * bytes_per_element

    # Convert bytes into mebibytes (MiB).
    memory_mib = memory_bytes / (1024 ** 2)

    # Display tensor structure and hardware allocation.
    print(f"Shape: {tensor.shape}")
    print(f"Data type: {tensor.dtype}")
    print(f"Device: {tensor.device}")

    # Display statistical properties.
    print(f"Minimum: {tensor.min().item():.4f}")
    print(f"Maximum: {tensor.max().item():.4f}")
    print(f"Mean: {tensor.mean().item():.4f}")
    print(f"Standard deviation: {tensor.std().item():.4f}")

    # Display tensor memory information.
    print(f"Total elements: {total_elements:,}")
    print(f"Tensor size: {memory_mib:.2f} MiB")


# ============================================================
# 4. MODEL PARAMETER INSPECTION
# ============================================================

def inspect_parameters(model: nn.Module) -> None:
    """Display individual trainable parameters and their total count."""

    # Initialize an accumulator for trainable parameters.
    total_parameters = 0

    # Iterate through all named parameters registered in the model.
    for name, parameter in model.named_parameters():

        # Include only parameters that require gradient computation.
        if parameter.requires_grad:

            # Count the numerical elements in the parameter tensor.
            parameter_count = parameter.numel()

            # Add the current parameter count to the running total.
            total_parameters += parameter_count

            # Display the parameter name, dimensions and element count.
            print(
                f"{name}: "
                f"{tuple(parameter.shape)} | "
                f"{parameter_count:,} parameters"
            )

    # Display the total number of trainable parameters.
    print(f"\nTotal learnable parameters: {total_parameters:,}")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main() -> None:
    """Initialize and test the double convolution block."""

    # Display the selected computational device.
    print(f"Using device: {DEVICE}")

    # --------------------------------------------------------
    # Step 1 — Model initialization
    # --------------------------------------------------------

    # Instantiate the DoubleConv class.
    # Transfer its parameters and buffers to the selected device.
    block = DoubleConv(
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
    ).to(DEVICE)

    # Enable training behaviour so BatchNorm uses batch statistics.
    # PyTorch modules are in training mode by default.
    block.train()

    # Display the complete neural network architecture.
    print("\n--- Model Architecture ---")
    print(block)

    # --------------------------------------------------------
    # Step 2 — Generate a simulated input batch
    # --------------------------------------------------------

    # Generate four random RGB images.
    # The resulting tensor follows the NCHW convention.
    #
    # N = Batch size
    # C = Colour channels
    # H = Height
    # W = Width

    image = torch.rand(
        BATCH_SIZE,
        IN_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
    )

    # Inspect the randomly generated input tensor.
    print("\n--- Input Tensor ---")
    inspect_tensor(image)

    # --------------------------------------------------------
    # Step 3 — Forward propagation
    # --------------------------------------------------------

    # Disable gradient tracking for this demonstration.
    # BatchNorm will still use batch statistics and update
    # its running statistics because the block is in training mode.
    with torch.no_grad():

        # Pass the input batch through the DoubleConv block.
        output = block(image)

    # --------------------------------------------------------
    # Step 4 — Inspect the output tensor
    # --------------------------------------------------------

    print("\n--- Output Tensor ---")
    inspect_tensor(output)

    # --------------------------------------------------------
    # Step 5 — Inspect learnable parameters
    # --------------------------------------------------------

    print("\n--- Learnable Parameters ---")
    inspect_parameters(block)

    # --------------------------------------------------------
    # Step 6 — Validate the output dimensions
    # --------------------------------------------------------

    # Define the expected output tensor dimensions.
    expected_shape = (
        BATCH_SIZE,
        OUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    # Raise an AssertionError if the output dimensions are incorrect.
    assert output.shape == expected_shape, (
        f"Expected shape {expected_shape}, received {output.shape}"
    )

    # Verify that ReLU has removed negative activation values.
    assert output.min().item() >= 0, "Negative values detected after ReLU."

    # Confirm that the validation checks passed.
    print("\nAll validation checks passed.")


# ============================================================
# 6. PROGRAM ENTRY POINT
# ============================================================

# Execute main() only when this file is run directly.
# This allows DoubleConv to be imported into future model files.
if __name__ == "__main__":
    main()