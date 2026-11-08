from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

# run-config model name -> (model_fn(seed) -> nn.Module, loss_fn(logits, y), data_fn() -> (x, y))
MODELS = {"spiral": (spiral_mlp, spiral_loss, make_spiral)}
