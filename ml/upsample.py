import torch
import torch.nn as nn

# Support standalone execution and package imports.
if __package__:
    from .encoder import Encoder
    from .bottleneck import Bottleneck
else:
    from encoder import Encoder
    from bottleneck import Bottleneck

# ============================================================
# 1. UPSAMPLING ARCHITECTURE
# ============================================================

class Upsample(nn.Module):
    """Increase spatial resolution using transposed convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:

        # Initialize the parent nn.Module class.
        super().__init__()

        # Initialize the transposed convolutional layer.
        self.transposed_conv = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
        )

    # ========================================================
    # 2. FORWARD PROPAGATION
    # ========================================================

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample the incoming feature tensor."""

        # Apply the transposed convolution.
        return self.transposed_conv(x)
    
# ============================================================
# 3. UPSAMPLING INTEGRATION TEST
# ============================================================

if __name__ == "__main__":

    # Select the computational device.
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Initialize the encoder and bottleneck.
    encoder = Encoder().to(device)
    bottleneck = Bottleneck().to(device)

    # Initialize your upsampling module.
    upsample = Upsample(256, 128).to(device)

    # Enable evaluation mode.
    encoder.eval()
    bottleneck.eval()
    upsample.eval()

    # Generate a simulated RGB image.
    image = torch.rand(1, 3, 512, 512, device=device)

    # Perform forward propagation.
    with torch.no_grad():

        # Extract encoded features and skip connections.
        encoded, skip1, skip2, skip3, skip4 = encoder(image)

        # Process the deepest feature representation.
        bottleneck_output = bottleneck(encoded)

        # Upsample the bottleneck output.
        upsampled_output = upsample(bottleneck_output)

    # Inspect tensor dimensions.
    print(f"Encoder output: {encoded.shape}")
    print(f"Bottleneck output: {bottleneck_output.shape}")
    print(f"Upsampled output: {upsampled_output.shape}")
    print(f"Skip 4: {skip4.shape}")

    # Calculate the number of learnable parameters.
    parameter_count = sum(
        parameter.numel()
        for parameter in upsample.parameters()
        if parameter.requires_grad
    )

    print(f"Learnable parameters: {parameter_count:,}")