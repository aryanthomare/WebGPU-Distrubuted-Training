from host.models.cnn import lenet5, mnist_cnn
from host.models.mnist import load_mnist, mnist_mlp
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

# run-config model name -> (model_fn(seed) -> nn.Module, loss_fn(logits, y), data_fn() -> (x, y))
MODELS = {
    "spiral": (spiral_mlp, spiral_loss, make_spiral),
    "mnist-mlp": (mnist_mlp, spiral_loss, load_mnist),  # spiral_loss is plain cross-entropy
    "mnist-cnn": (mnist_cnn, spiral_loss, load_mnist),
    "lenet5": (lenet5, spiral_loss, load_mnist),
}
