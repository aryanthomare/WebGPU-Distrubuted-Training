"""CNNs over MNIST-shaped rows (N, 784): the mnist-cnn model, and a "zoo" model used only for fixtures, which in one
graph uses every CNN building block the device kernels support (docs/assumptions.md, "CNNs")."""
import torch
from torch import nn


def mnist_cnn(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Unflatten(1, (1, 28, 28)),
        nn.Conv2d(1, 8, 5), nn.ReLU(), nn.MaxPool2d(2),     # 8 x 12 x 12
        nn.Conv2d(8, 16, 5), nn.ReLU(), nn.MaxPool2d(2),    # 16 x 4 x 4
        nn.Flatten(), nn.Linear(256, 10))


class _Zoo(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 3, stride=2, padding=1, bias=False)          # 8 x 14 x 14
        self.depthwise = nn.Conv2d(8, 8, 3, padding=2, dilation=2, groups=8)    # 8 x 14 x 14
        self.res = nn.Conv2d(8, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(3, 2, 1)                                       # 8 x 7 x 7
        self.branch_a, self.branch_b = nn.Conv2d(8, 4, 1), nn.Conv2d(8, 4, 3, padding=1)
        self.avg = nn.AvgPool2d(2, padding=1, count_include_pad=False)          # 8 x 4 x 4
        self.mix = nn.Conv2d(8, 8, 1)
        self.head = nn.Linear(8, 10)

    def forward(self, x):
        x = nn.functional.leaky_relu(self.stem(x.view(-1, 1, 28, 28)), 0.1)
        x = nn.functional.elu(self.depthwise(x))
        x = nn.functional.gelu(x + self.res(x))                                # residual add
        x = torch.tanh(self.pool(x))
        x = torch.cat([torch.sigmoid(self.branch_a(x)), nn.functional.hardswish(self.branch_b(x))], 1)
        x = nn.functional.relu6(self.avg(x))
        x = nn.functional.softplus(self.mix(x)).relu()
        return self.head(nn.functional.adaptive_avg_pool2d(x, 1).flatten(1))  # global average pooling


def cnn_zoo(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return _Zoo()
