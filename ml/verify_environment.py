import numpy as np
import matplotlib as mpl
import cv2
import torch

print(f"NumPy version: {np.__version__}")
print(f"Matplotlib version: {mpl.__version__}")
print(f"OpenCV version: {cv2.__version__}")
print(f"PyTorch version: {torch.__version__}")

if torch.backends.mps.is_available():
    device = torch.device("mps")

else:
    device = torch.device("cpu")

print(f"Using device: {device}")


tensor = torch.rand(3, 3, device = device)
print("Original tensor:")
print(tensor)
print(f"Shape: {tensor.shape}")
print(f"Data type: {tensor.dtype}")
print(f"Tensor device: {tensor.device}")

doubled_tensor = tensor * 2
print("Doubled tensor:")
print(doubled_tensor)
