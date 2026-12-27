import torch
import torch.nn as nn

# Support standalone execution and package imports.
if __package__:
    from .double_conv import DoubleConv
    from .upsample import Upsample
    from .encoder import Encoder
    from .bottleneck import Bottleneck
else:
    from double_conv import DoubleConv
    from upsample import Upsample
    from encoder import Encoder
    from bottleneck import Bottleneck

# ============================================================
# 1. DECODER BLOCK ARCHITECTURE
# ============================================================

class DecoderBlock(nn.Module):
    """Upsample and combine decoder features with encoder features."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:

        # Initialize the parent nn.Module class.
        super().__init__()

        # Initialize the upsampling module.
        self.upsample = Upsample(in_channels, out_channels)

        # Initialize the double convolution block.
        self.double_conv = DoubleConv(out_channels * 2, out_channels)

    # ========================================================
    # 2. FORWARD PROPAGATION
    # ========================================================

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """Upsample, concatenate and refine feature maps."""

        # Step 1 — Upsample the incoming tensor.
        x = self.upsample(x)

        # Verify that both tensors have matching spatial dimensions.
        if x.shape[2:] != skip.shape[2:]:
            raise ValueError(
                f"Spatial dimension mismatch: "
                f"{x.shape[2:]} vs {skip.shape[2:]}"
            )

        # Step 2 — Concatenate along the channel dimension.
        x = torch.cat([x, skip], dim=1)

        # Step 3 — Refine the combined feature representation.
        return self.double_conv(x)