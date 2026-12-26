import torch
import torch.nn as nn

# Support execution as a standalone script or imported module.
if __package__:
    from .double_conv import DoubleConv
else:
    from double_conv import DoubleConv


# ============================================================
# 1. ENCODER ARCHITECTURE
# ============================================================

class Encoder(nn.Module):
    """Extract features at four resolutions for a U-Net decoder."""

    def __init__(self, in_channels: int = 3) -> None:
        # Initialize PyTorch's parent module.
        super().__init__()

        # Each stage learns its own convolutional filters
        # and Batch Normalization parameters.
        self.encoder1 = DoubleConv(in_channels, 16)
        self.encoder2 = DoubleConv(16, 32)
        self.encoder3 = DoubleConv(32, 64)
        self.encoder4 = DoubleConv(64, 128)

        # Initialize a reusable Max Pooling layer.
        # Reduce height and width by half at each stage.
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

    # ========================================================
    # 2. FORWARD PROPAGATION
    # ========================================================

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]:
        """Return the bottleneck input and four skip connections."""

        # ----------------------------------------------------
        # Stage 1 — High-resolution feature extraction
        # ----------------------------------------------------

        # [1, 3, 512, 512] -> [1, 16, 512, 512]
        skip1 = self.encoder1(x)

        # [1, 16, 512, 512] -> [1, 16, 256, 256]
        x = self.pool(skip1)

        # ----------------------------------------------------
        # Stage 2 — Intermediate feature extraction
        # ----------------------------------------------------

        # [1, 16, 256, 256] -> [1, 32, 256, 256]
        skip2 = self.encoder2(x)

        # [1, 32, 256, 256] -> [1, 32, 128, 128]
        x = self.pool(skip2)

        # ----------------------------------------------------
        # Stage 3 — Deeper feature extraction
        # ----------------------------------------------------

        # [1, 32, 128, 128] -> [1, 64, 128, 128]
        skip3 = self.encoder3(x)

        # [1, 64, 128, 128] -> [1, 64, 64, 64]
        x = self.pool(skip3)

        # ----------------------------------------------------
        # Stage 4 — High-level feature extraction
        # ----------------------------------------------------

        # [1, 64, 64, 64] -> [1, 128, 64, 64]
        skip4 = self.encoder4(x)

        # [1, 128, 64, 64] -> [1, 128, 32, 32]
        encoded = self.pool(skip4)

        # Return the final downsampled tensor alongside
        # the preserved feature maps for the future decoder.
        return encoded, skip1, skip2, skip3, skip4


# ============================================================
# 3. ENCODER TESTING
# ============================================================

if __name__ == "__main__":

    # Select the computational device.
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Instantiate the encoder and transfer it to the device.
    encoder = Encoder().to(device)

    # Generate a simulated RGB image.
    image = torch.rand(1, 3, 512, 512, device=device)

    # Enable evaluation mode to preserve BatchNorm statistics.
    encoder.eval()

    # Perform forward propagation without tracking gradients.
    with torch.no_grad():
        encoded, skip1, skip2, skip3, skip4 = encoder(image)

    # Display the computational device and input dimensions.
    print(f"Device: {device}")
    print(f"Input: {image.shape}")

    # Iterate through the preserved feature maps.
    for stage, skip in enumerate(
        (skip1, skip2, skip3, skip4), start=1
    ):
        print(f"Skip {stage}: {skip.shape}")

    # Display the final encoded representation.
    print(f"Encoded: {encoded.shape}")

    # Calculate the total number of trainable parameters.
    parameter_count = sum(
        p.numel()
        for p in encoder.parameters()
        if p.requires_grad
    )

    print(f"Learnable parameters: {parameter_count:,}")