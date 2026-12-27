import torch
import torch.nn as nn

# Support standalone execution and package imports.
if __package__:
    from .encoder import Encoder
    from .bottleneck import Bottleneck
    from .decoder import Decoder
else:
    from encoder import Encoder
    from bottleneck import Bottleneck
    from decoder import Decoder

# ============================================================
# 1. U-NET ARCHITECTURE
# ============================================================

class UNet(nn.Module):
    """Perform pixel-level semantic segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
    ) -> None:

        # Initialize the parent nn.Module class.
        super().__init__()

        # Initialize the encoder.
        self.encoder = Encoder(in_channels)

        # Initialize the bottleneck.
        self.bottleneck = Bottleneck()

        # Initialize the decoder.
        self.decoder = Decoder()

        # Initialize the final 1 x 1 convolution.
        self.final_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    # ========================================================
    # 2. FORWARD PROPAGATION
    # ========================================================

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate raw segmentation logits."""

        # Step 1 — Extract features and skip connections.
        encoded, skip1, skip2, skip3, skip4 = self.encoder(x)

        # Step 2 — Process the deepest feature representation.
        bottleneck_output = self.bottleneck(encoded)

        # Step 3 — Reconstruct spatial features.
        decoder_output = self.decoder(
            bottleneck_output,
            skip1,
            skip2,
            skip3,
            skip4,
        )

        # Step 4 — Generate pixel-level prediction logits.
        logits = self.final_conv(decoder_output)

        # Step 5 — Return logits.
        return logits

# ============================================================
# 3. U-NET INTEGRATION TEST
# ============================================================

if __name__ == "__main__":

    # Select the computational device.
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Initialize the complete U-Net model.
    model = UNet().to(device)

    # Enable evaluation mode.
    model.eval()

    # Generate a simulated RGB floor-plan image.
    image = torch.rand(1, 3, 512, 512, device=device)

    # Perform forward propagation.
    with torch.no_grad():

        # Generate raw segmentation scores.
        logits = model(image)

        # Convert logits into probabilities.
        probabilities = torch.sigmoid(logits)

        # Generate a binary segmentation mask.
        mask = (probabilities >= 0.5).float()

    # Display tensor dimensions.
    print(f"Input shape: {image.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Probability shape: {probabilities.shape}")
    print(f"Mask shape: {mask.shape}")

    # Calculate total trainable parameters.
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Learnable parameters: {parameter_count:,}")

    # Calculate parameter storage in MiB.
    parameter_memory = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / (1024 ** 2)

    print(f"Parameter memory: {parameter_memory:.2f} MiB")

    # Validate output dimensions.
    assert logits.shape == (1, 1, 512, 512)

    # Validate probability range.
    assert probabilities.min().item() >= 0
    assert probabilities.max().item() <= 1

    print("All validation checks passed.")