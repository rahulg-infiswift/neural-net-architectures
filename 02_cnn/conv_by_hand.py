"""
A convolution, computed by hand, on a tiny image.

A convolution slides a small filter (kernel) over the image. At each position
it multiplies the filter with the patch underneath and sums the result.
The SAME filter is used at every position (weight sharing), so a feature
detector learned in one place works everywhere.

Run:  python 02_cnn/conv_by_hand.py
"""

import numpy as np
import torch
import torch.nn.functional as F

np.set_printoptions(linewidth=120)

# 6x6 image: dark on the left, bright on the right -> a vertical edge in the middle
image = np.array([
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
    [0, 0, 0, 9, 9, 9],
], dtype=float)

# 3x3 vertical-edge filter: responds when right side is brighter than left side
vertical_edge = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1],
], dtype=float)

horizontal_edge = vertical_edge.T


def conv2d(img, k):
    """'Valid' convolution (no padding, stride 1). Deep-learning libraries actually
    compute cross-correlation (no kernel flip) and still call it convolution."""
    kh, kw = k.shape
    H, W = img.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            patch = img[i:i + kh, j:j + kw]
            out[i, j] = (patch * k).sum()
    return out


print("Image:\n", image)
print("\nVertical-edge filter:\n", vertical_edge)

# Show one position in detail
patch = image[0:3, 2:5]
print("\nAt output position (0, 2), the patch under the filter is:\n", patch)
print("patch * filter =\n", patch * vertical_edge, f"\nsum = {(patch * vertical_edge).sum()}")

v = conv2d(image, vertical_edge)
h = conv2d(image, horizontal_edge)
print("\nFull output, vertical-edge filter (big values = edge found):\n", v)
print("\nFull output, horizontal-edge filter (no horizontal edges here):\n", h)

# Check against PyTorch: (batch, channels, H, W)
t_img = torch.tensor(image)[None, None]
t_k = torch.tensor(vertical_edge)[None, None]
torch_out = F.conv2d(t_img, t_k)[0, 0].numpy()
print(f"\nMatches torch F.conv2d: {np.allclose(v, torch_out)}")

print(f"""
Parameter count to look at the whole 6x6 image:
  conv layer, one 3x3 filter : {vertical_edge.size} weights (+1 bias), any image size
  dense layer, one neuron    : {image.size} weights, grows with the image
In a CNN these filter values are not hand-picked: they are LEARNED by backprop.
See cnn_pytorch.py, which plots the filters it learns.
""")
