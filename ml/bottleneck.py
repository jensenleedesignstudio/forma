import torch
import torch.nn as nn

# Support both importing ml.bottleneck and running this file directly.
if __package__:
    from .double_conv import DoubleConv
else:
    from double_conv import DoubleConv


# ============================================================
# 1. BOTTLENECK ARCHITECTURE
# ============================================================

class Bottleneck(nn.Module):
    """Process the encoder's lowest-resolution features before decoding."""

    def __init__(
        self,
        in_channels: int = 128,
        out_channels: int = 256,
    ) -> None:
        # Initialize nn.Module before registering any child layers.
        super().__init__()

        # DoubleConv applies Conv2d -> BatchNorm2d -> ReLU twice.
        # With the defaults, the first convolution expands 128 channels
        # to 256. The second learns features across all 256 channels.
        self.conv = DoubleConv(in_channels, out_channels)

    # ========================================================
    # 2. FORWARD PROPAGATION
    # ========================================================

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform [N, in_channels, H, W] into [N, out_channels, H, W]."""

        # Both 3 x 3 convolutions use stride 1 and padding 1.
        # This keeps the spatial grid intact for the decoder.
        # [1, 128, 32, 32] -> [1, 256, 32, 32]
        return self.conv(x)


# ============================================================
# 3. ENCODER AND BOTTLENECK INTEGRATION TEST
# ============================================================

def main() -> None:
    """Check that the encoder output fits the bottleneck."""

    # --------------------------------------------------------
    # Step 1 — Prepare the encoder and bottleneck
    # --------------------------------------------------------

    # Only this demonstration needs to construct an encoder.
    if __package__:
        from .encoder import Encoder
    else:
        from encoder import Encoder

    # Use the Mac GPU when MPS is available, with CPU as the fallback.
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Keep both modules on the same device as the input tensor.
    encoder = Encoder().to(device)
    bottleneck = Bottleneck().to(device)

    # Use stored BatchNorm statistics so random test images cannot update them.
    encoder.eval()
    bottleneck.eval()

    # --------------------------------------------------------
    # Step 2 — Pass a simulated image through both modules
    # --------------------------------------------------------

    # NCHW order means batch size, colour channels, height and width.
    image = torch.rand(1, 3, 512, 512, device=device)

    # Skip recording gradients because this test only inspects shapes.
    with torch.no_grad():
        # Four pooling stages reduce each spatial dimension by a factor of 16.
        # Keep the pooled tensor in encoded. The *_ collects the four
        # skip tensors that the decoder will use in the full U-Net.
        # [1, 3, 512, 512] -> [1, 128, 32, 32]
        encoded, *_ = encoder(image)

        # Double the channel count while keeping the 32 x 32 resolution.
        bottleneck_output = bottleneck(encoded)

    # --------------------------------------------------------
    # Step 3 — Inspect tensor shapes and trainable parameters
    # --------------------------------------------------------

    # Compare the input, encoder output and bottleneck output.
    print(f"Device: {device}")
    print(f"Input: {image.shape}")
    print(f"Encoder output: {encoded.shape}")
    print(f"Bottleneck output: {bottleneck_output.shape}")

    # numel() counts individual values in each trainable parameter tensor.
    # The total includes convolution weights and BatchNorm scales and shifts.
    parameter_count = sum(
        parameter.numel()
        for parameter in bottleneck.parameters()
        if parameter.requires_grad
    )
    print(f"Learnable parameters: {parameter_count:,}")


# ============================================================
# 4. PROGRAM ENTRY POINT
# ============================================================

# Run the demonstration only when this file is the entry point.
if __name__ == "__main__":
    main()
