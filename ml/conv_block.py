import torch 
import torch.nn as nn

class ConvBlock(nn.Module):
    """
    A convolutional block that consists of a convolutional layer,
    followed by a ReLU activation function and a max pooling layer.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()

        # Initialize the learnable convolutional layer.
        self.conv_layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

        # Initialize the nonlinear activation function.
        self.relu = nn.ReLU()

        # Initialize spatial downsampling.
        self.pooling_layer = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.conv_layer(x)
        x = self.relu(x)
        x = self.pooling_layer(x)
        return x

if __name__ == "__main__":

    block = ConvBlock(3, 16)

    image = torch.rand(1, 3, 512, 512)

    with torch.no_grad():
        output = block(image)

    print(block)
    print(f"Input shape: {image.shape}")
    print(f"Output shape: {output.shape}")