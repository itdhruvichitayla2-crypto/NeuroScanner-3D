
import torch
from unet_model import UNet

model = UNet()

print("\n========== NEUROSCAN AI - U-NET SUMMARY ==========\n")

total_parameters = 0

for name, parameter in model.named_parameters():

    count = parameter.numel()
    total_parameters += count

    print(f"{name:45} {count:10,}")

print("\n-----------------------------------------------")
print("Total parameters:", f"{total_parameters:,}")
print("Model size:", f"{total_parameters * 4 / (1024 ** 2):.2f} MB")
print("Input channels: 1")
print("Output channels: 1")
print("Input resolution: 128 x 128")
print("Architecture: U-Net")
print("Framework: PyTorch")

print("\nModel summary completed.")
