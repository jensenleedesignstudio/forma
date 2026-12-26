import torch 
import torch.nn as nn

class DoubleConv(nn.Module):
    """Apply two consecutive convolution and activation operations."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

if __name__ == "__main__":
    block = DoubleConv(3, 16)

    image = torch.rand(1, 3, 512, 512)

    with torch.no_grad():
        output = block(image)

    print(block)
    print(f"Input shape: {image.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {sum(p.numel() for p in block.parameters()):,}")