from host.models.cnn import lenet5, mnist_cnn, mnist_resnet
from host.models.gpt import gpt, lm_loss
from host.models.shakespeare import load_shakespeare
from host.models.mnist import load_mnist, mnist_mlp
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp
from host.models.vae_moe import load_pictures, mnist_moe, mnist_vae, vae_loss

# run-config model name -> (model_fn(seed) -> nn.Module, loss_fn(logits, y), data_fn() -> (x, y));
# a text model's data_fn(stride) also gives windows every `stride` characters: (x, y, pos)
MODELS = {
    "spiral": (spiral_mlp, spiral_loss, make_spiral),
    "mnist-mlp": (mnist_mlp, spiral_loss, load_mnist),  # spiral_loss is plain cross-entropy
    "mnist-cnn": (mnist_cnn, spiral_loss, load_mnist),
    "mnist-resnet": (mnist_resnet, spiral_loss, load_mnist),
    "mnist-vae": (mnist_vae, vae_loss, load_pictures),
    "mnist-moe": (mnist_moe, spiral_loss, load_mnist),
    "lenet5": (lenet5, spiral_loss, load_mnist),
    # nanoGPT's "baby GPT" (README) and shakespeare_char config on tiny-Shakespeare characters: dropout 0, and no biases
    # (nanoGPT's train.py default; attention's key bias has a zero gradient that Adam would turn into float noise)
    "nanogpt-baby": (lambda seed, dropout=0.0: gpt(seed, block=64, layers=4, heads=4, width=128, bias=False, dropout=dropout), lm_loss,
                     lambda stride=0: load_shakespeare(64, stride)),
    "nanogpt-char": (lambda seed, dropout=0.0: gpt(seed, block=256, layers=6, heads=6, width=384, bias=False, dropout=dropout), lm_loss,
                     lambda stride=0: load_shakespeare(256, stride)),
    "gpt-tiny": (lambda seed, dropout=0.0: gpt(seed, block=16, layers=2, heads=2, width=32, bias=False, dropout=dropout), lm_loss,  # tests
                 lambda stride=0: load_shakespeare(16, stride)),
}
TEXT_BLOCKS = {"nanogpt-baby": 64, "nanogpt-char": 256, "gpt-tiny": 16}  # window length of each text model
