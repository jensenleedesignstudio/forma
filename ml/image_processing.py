from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Resolve the absolute path to the image relative to this script.
IMAGE_PATH = Path(__file__).resolve().parents[1] / "frontend/src/assets/hero.png"

# Define the target image dimensions (width, height).
IMAGE_SIZE = (512, 512)

# Use Apple's GPU acceleration if available, otherwise use the CPU.
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path: Path) -> torch.Tensor:
    """Load, resize and normalize an image into a batched RGB tensor."""

    # Load the image as a NumPy array in BGR format.
    image = cv2.imread(str(image_path))

    # Raise an exception if OpenCV cannot load the image.
    if image is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")

    # Resize the image to the configured spatial dimensions.
    image = cv2.resize(image, IMAGE_SIZE)

    # Convert OpenCV's BGR colour ordering to RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert the image into a PyTorch-compatible tensor.
    image_tensor = (
        torch.from_numpy(image)  # Convert NumPy array to PyTorch tensor.
        .float()                 # Convert uint8 to float32.
        .div(255.0)              # Normalize pixel values to [0, 1].
        .permute(2, 0, 1)        # Rearrange HWC to CHW.
        .unsqueeze(0)            # Add batch dimension to produce NCHW.
    )

    # Return tensor with shape [1, 3, 512, 512].
    return image_tensor


# ============================================================
# 3. TENSOR INSPECTION
# ============================================================

def inspect_tensor(tensor: torch.Tensor) -> None:
    """Display tensor properties and calculate its logical memory size."""

    # Calculate the total number of numerical elements.
    total_elements = tensor.numel()

    # Determine the number of bytes occupied by each element.
    bytes_per_element = tensor.element_size()

    # Calculate the tensor's logical data size in bytes.
    memory_bytes = total_elements * bytes_per_element

    # Convert bytes into mebibytes (MiB).
    memory_mib = memory_bytes / (1024 ** 2)

    # Display tensor properties.
    print(f"Shape: {tensor.shape}")
    print(f"Data type: {tensor.dtype}")
    print(f"Device: {tensor.device}")
    print(f"Minimum: {tensor.min().item():.4f}")
    print(f"Maximum: {tensor.max().item():.4f}")
    print(f"Total elements: {total_elements:,}")
    print(f"Bytes per element: {bytes_per_element}")
    print(f"Tensor size: {memory_mib:.2f} MiB")


# ============================================================
# 4. IMAGE VISUALIZATION
# ============================================================

def display_image(tensor: torch.Tensor) -> None:
    """Display the first RGB image from a batched tensor."""

    # Prepare the tensor for visualization using Matplotlib.
    image = (
        tensor[0]              # Select the first image in the batch.
        .detach()              # Disconnect from the computational graph.
        .cpu()                 # Transfer to CPU memory if necessary.
        .permute(1, 2, 0)      # Rearrange CHW to HWC.
        .numpy()               # Convert to a NumPy array.
    )

    # Create a figure and display the image.
    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.axis("off")
    plt.title("Preprocessed Image")
    plt.tight_layout()
    plt.show()


# ============================================================
# 5. FEATURE MAP VISUALIZATION
# ============================================================

def display_feature_maps(tensor: torch.Tensor, title: str) -> None:
    """Display 16 feature maps in a 4 × 4 grid."""

    # Select the first image while preserving all feature channels.
    feature_maps = tensor[0].detach().cpu().numpy()

    # Create a figure for the 16 feature maps.
    plt.figure(figsize=(12, 12))

    # Add a title identifying the processing stage.
    plt.suptitle(title, fontsize=16)

    # Iterate through all 16 feature maps.
    for i in range(16):

        # Create a subplot at the corresponding grid position.
        plt.subplot(4, 4, i + 1)

        # Display the current feature map in grayscale.
        plt.imshow(feature_maps[i], cmap="gray")

        # Label the feature map and hide axis markings.
        plt.title(f"Feature Map {i + 1}")
        plt.axis("off")

    # Adjust subplot spacing to prevent overlapping labels.
    plt.tight_layout()
    plt.show()


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main() -> None:
    """Execute the image preprocessing and CNN demonstration."""

    # Display the selected computational device.
    print(f"Using device: {DEVICE}")

    # --------------------------------------------------------
    # Step 1 — Image preprocessing
    # --------------------------------------------------------

    # Load and preprocess the image, then transfer it to the device.
    image_tensor = preprocess_image(IMAGE_PATH).to(DEVICE)

    # Inspect and visualize the original input tensor.
    print("\n--- Input Tensor ---")
    inspect_tensor(image_tensor)
    display_image(image_tensor)

    # --------------------------------------------------------
    # Step 2 — Neural network layer initialization
    # --------------------------------------------------------

    # Initialize a convolutional layer with 16 learnable filters.
    conv_layer = nn.Conv2d(
        in_channels=3,     # RGB input channels.
        out_channels=16,   # Number of output feature maps.
        kernel_size=3,     # Each filter has a 3 × 3 spatial kernel.
        stride=1,          # Move the kernel one pixel per step.
        padding=1,         # Preserve spatial dimensions.
    ).to(DEVICE)

    # Initialize the ReLU activation function.
    # Replaces negative values with zero.
    relu = nn.ReLU()

    # Initialize the Max Pooling layer.
    pooling_layer = nn.MaxPool2d(
        kernel_size=2,     # Examine each 2 × 2 region.
        stride=2,          # Move two pixels per step.
        padding=0,         # Do not add additional padding.
    )

    # --------------------------------------------------------
    # Step 3 — Forward propagation
    # --------------------------------------------------------

    # Disable gradient tracking because we are performing
    # a demonstration without training the network.
    with torch.no_grad():

        # Apply convolution to extract feature maps.
        # [1, 3, 512, 512] -> [1, 16, 512, 512]
        output = conv_layer(image_tensor)

        # Apply ReLU to introduce nonlinearity.
        # [1, 16, 512, 512] -> [1, 16, 512, 512]
        activated_output = relu(output)

        # Apply Max Pooling to reduce spatial dimensions.
        # [1, 16, 512, 512] -> [1, 16, 256, 256]
        pooled_output = pooling_layer(activated_output)

    # --------------------------------------------------------
    # Step 4 — Inspect convolutional output
    # --------------------------------------------------------

    print("\n--- After Convolution ---")
    inspect_tensor(output)
    display_feature_maps(output, "After Convolution")

    # --------------------------------------------------------
    # Step 5 — Inspect ReLU output
    # --------------------------------------------------------

    print("\n--- After ReLU ---")
    inspect_tensor(activated_output)
    display_feature_maps(activated_output, "After ReLU")

    # --------------------------------------------------------
    # Step 6 — Inspect Max Pooling output
    # --------------------------------------------------------

    print("\n--- After Max Pooling ---")
    inspect_tensor(pooled_output)
    display_feature_maps(pooled_output, "After Max Pooling")

    # --------------------------------------------------------
    # Step 7 — Inspect learnable parameters
    # --------------------------------------------------------

    # Count all trainable weights and biases in the convolution.
    parameter_count = sum(
        parameter.numel()
        for parameter in conv_layer.parameters()
        if parameter.requires_grad
    )

    # Display convolutional layer properties.
    print("\n--- Layer Parameters ---")
    print(f"Weight shape: {conv_layer.weight.shape}")
    print(f"Bias shape: {conv_layer.bias.shape}")
    print(f"Learnable parameters: {parameter_count}")


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

# Execute main() when this Python file is run directly.
if __name__ == "__main__":
    main()