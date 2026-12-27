import torch 
import torch.nn as nn

# Support standalone execution and package imports.
if __package__:
    from .decoder_block import DecoderBlock
    from .encoder import Encoder
    from .bottleneck import Bottleneck
else:
    from decoder_block import DecoderBlock
    from encoder import Encoder
    from bottleneck import Bottleneck

# ============================================================
# 1. DECODER ARCHITECTURE
# ============================================================

class Decoder(nn.Module):
    """Reconstruct spatial features using encoder skip connections."""

    def __init__(self) -> None:

        # Initialize the parent nn.Module class.
        super().__init__()

        # Initialize decoder stage 4.
        self.decoder4 = DecoderBlock(256, 128)

        # Initialize decoder stage 3.
        self.decoder3 = DecoderBlock(128, 64)

        # Initialize decoder stage 2.
        self.decoder2 = DecoderBlock(64, 32)

        # Initialize decoder stage 1.
        self.decoder1 = DecoderBlock(32, 16)

    # ========================================================
    # 2. FORWARD PROPAGATION
    # ========================================================

    def forward(
        self,
        x: torch.Tensor,
        skip1: torch.Tensor,
        skip2: torch.Tensor,
        skip3: torch.Tensor,
        skip4: torch.Tensor,
    ) -> torch.Tensor:
        """Progressively restore spatial resolution."""

        # Stage 4 — Combine with skip4.
        x = self.decoder4(x, skip4)

        # Stage 3 — Combine with skip3.
        x = self.decoder3(x, skip3)

        # Stage 2 — Combine with skip2.
        x = self.decoder2(x, skip2)

        # Stage 1 — Combine with skip1.
        x = self.decoder1(x, skip1)

        # Return the reconstructed feature tensor.
        return x

# ============================================================
# 3. DECODER INTEGRATION TEST
# ============================================================

if __name__ == "__main__":

    # Select the computational device.
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Initialize all three neural network components.
    encoder = Encoder().to(device)
    bottleneck = Bottleneck().to(device)
    decoder = Decoder().to(device)

    # Enable evaluation mode.
    encoder.eval()
    bottleneck.eval()
    decoder.eval()

    # Generate a simulated RGB image.
    image = torch.rand(1, 3, 512, 512, device=device)

    # Perform forward propagation.
    with torch.no_grad():

        # Extract features and preserve skip connections.
        encoded, skip1, skip2, skip3, skip4 = encoder(image)

        # Process the deepest feature representation.
        bottleneck_output = bottleneck(encoded)

        # Reconstruct spatial features using the decoder.
        decoder_output = decoder(
            bottleneck_output,
            skip1,
            skip2,
            skip3,
            skip4,
        )

    # Display tensor dimensions.
    print(f"Input: {image.shape}")
    print(f"Encoder output: {encoded.shape}")
    print(f"Bottleneck output: {bottleneck_output.shape}")
    print(f"Decoder output: {decoder_output.shape}")

    # Calculate the total trainable parameter count.
    parameter_count = sum(
        parameter.numel()
        for parameter in decoder.parameters()
        if parameter.requires_grad
    )

    print(f"Decoder parameters: {parameter_count:,}")

    # Validate the reconstructed spatial dimensions.
    assert decoder_output.shape == (1, 16, 512, 512)

    print("All validation checks passed.")