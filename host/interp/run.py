"""Run an IR graph with PyTorch, one node at a time (spec/ir.md, "Running a graph")."""
from collections.abc import Mapping

import torch

from host.interp.validate import resolve_op, validate_ir

_DTYPES = {"float32": torch.float32, "int32": torch.int32, "int64": torch.int64,
           "bool": torch.bool, "uint8": torch.uint8}


class InputError(ValueError):
    pass


# op -> positions of its matrix operands: rounded to bfloat16 for a bfloat16 device (protocol.md, hello.matmul_inputs)
_MATRICES = {"aten.mm.default": (0, 1), "aten.addmm.default": (1, 2), "aten.bmm.default": (0, 1)}
MATMUL_INPUTS = ("float32", "bfloat16")


def _matmul_inputs(value: str) -> str:
    if value not in MATMUL_INPUTS:
        raise ValueError(f"matmul_inputs must be one of {MATMUL_INPUTS}, not {value!r}")
    return value


def _decode(v, env: dict):
    if isinstance(v, dict):
        if "ref" in v:
            return env[v["ref"]]
        if "float" in v:
            return float(v["float"])  # "inf", "-inf", "nan"
        if "dtype" in v:
            return _DTYPES[v["dtype"]]
    if isinstance(v, list):
        return [_decode(x, env) for x in v]
    return v


def _check(kind: str, inp: dict, t: torch.Tensor) -> None:
    key = inp.get("state_dict") or inp.get("batch_name") or inp.get("state_name")
    if t.dtype != _DTYPES[inp["dtype"]]:
        raise InputError(f"{kind} {key!r}: dtype {t.dtype} does not match the graph ({inp['dtype']})")
    if list(t.shape) != inp["shape"]:
        raise InputError(f"{kind} {key!r}: shape {list(t.shape)} does not match the graph {inp['shape']}")


def _bind(ir: dict, params: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor],
          hyper: Mapping[str, float], state: Mapping[str, torch.Tensor]) -> dict:
    """`params` holds the weights set: params and consts by state_dict name. Missing state entries are zeros."""
    expected = {i["state_dict"] for i in ir["inputs"] if i["role"] in ("param", "const")}
    if missing := sorted(expected - set(params)):
        raise InputError(f"weights: missing {missing}")
    if extra := sorted(set(params) - expected):
        raise InputError(f"weights: unexpected {extra}")
    env = {}
    for inp in ir["inputs"]:
        if inp["role"] in ("param", "const"):
            env[inp["name"]] = params[inp["state_dict"]]
            _check("weight", inp, env[inp["name"]])
        elif inp["role"] == "state":
            zeros = torch.zeros(inp["shape"], dtype=_DTYPES[inp["dtype"]])
            env[inp["name"]] = state.get(inp["state_name"], zeros)
            _check("state", inp, env[inp["name"]])
        elif inp["role"] == "batch":
            if inp["batch_name"] not in batch:
                raise InputError(f"batch: missing {inp['batch_name']!r}")
            env[inp["name"]] = batch[inp["batch_name"]]
            _check("batch", inp, env[inp["name"]])
        else:
            if inp["hyper_name"] not in hyper:
                raise InputError(f"hyper: missing {inp['hyper_name']!r}")
            env[inp["name"]] = torch.tensor(hyper[inp["hyper_name"]], dtype=_DTYPES[inp["dtype"]])
    return env


def _refs(v):
    if isinstance(v, dict):
        if "ref" in v:
            yield v["ref"]
    elif isinstance(v, list):
        for x in v:
            yield from _refs(x)


def _frees(ir: dict) -> list[list[str]]:
    """Per node, the values no later node reads (graph outputs are kept): dropping them after that node keeps
    host memory near one step's live set instead of every value of the step (a GPT step holds many GB)."""
    last = {}
    for i, node in enumerate(ir["nodes"]):
        for name in (o["name"] for o in node.get("outs") or [] if o) if "outs" in node else [node["name"]]:
            last[name] = i  # an output nobody reads goes right away
        for name in _refs([node["args"], list(node["kwargs"].values())]):
            last[name] = i
    keep = {o["ref"] for o in ir["outputs"]} | {i["name"] for i in ir["inputs"]}
    frees = [[] for _ in ir["nodes"]]
    for name, i in last.items():
        if name not in keep:
            frees[i].append(name)
    return frees


def _execute(ir: dict, env: dict, record: dict | None = None, state: dict | None = None, matmul_inputs: str = "float32"
             ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Returns the new params and the loss; writes the new state into `state` by state_name. matmul_inputs
    "bfloat16": the matrix operands of every mm, addmm and bmm are rounded to bfloat16 first (products exact in float32)."""
    rounded = _MATRICES if matmul_inputs == "bfloat16" else {}
    frees = _frees(ir) if record is None else [[] for _ in ir["nodes"]]  # record keeps every value
    for node, free in zip(ir["nodes"], frees):
        # decode kwargs value by value: the kwargs object itself may have a key like "dtype" that looks like a tag
        kwargs = {k: _decode(v, env) for k, v in node["kwargs"].items()}
        args = _decode(node["args"], env)
        if node["op"] == "aten.view.default":  # graph values are packed (spec/ir.md); torch's may be strided
            args[0] = args[0].contiguous()
        for i in rounded.get(node["op"], ()):
            args[i] = args[i].to(torch.bfloat16).to(torch.float32)
        result = resolve_op(node["op"])(*args, **kwargs)
        if "outs" in node:  # multi-output: bind each used output by its name
            for o, t in zip(node["outs"], result):
                if o is not None:
                    env[o["name"]] = t
        else:
            env[node["name"]] = result
        for name in free:
            env.pop(name, None)
    if record is not None:  # inputs first, then nodes, in graph order (env keeps insertion order)
        record.update(env)
    sd = {i["name"]: i["state_dict"] for i in ir["inputs"] if i["role"] == "param"}
    new = {sd[o["replaces"]]: env[o["ref"]] for o in ir["outputs"] if o["role"] == "param"}
    loss = next(env[o["ref"]] for o in ir["outputs"] if o["role"] == "loss")
    if state is not None:
        names = {i["name"]: i["state_name"] for i in ir["inputs"] if i["role"] == "state"}
        state.update({names[o["replaces"]]: env[o["ref"]] for o in ir["outputs"] if o["role"] == "state"})
    return new, loss


def run_step(ir: dict, params: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor],
             hyper: Mapping[str, float], record: dict[str, torch.Tensor] | None = None,
             state: dict[str, torch.Tensor] | None = None, matmul_inputs: str = "float32"
             ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """With `record`, also fills it with every input (by graph name) and every node output (by node name).
    `state` (version 3 graphs): optimizer state by state_name, read and updated in place; missing entries are zeros.
    `matmul_inputs`: as the device computes (protocol.md, hello.matmul_inputs)."""
    validate_ir(ir)
    state = {} if state is None else state
    return _execute(ir, _bind(ir, params, batch, hyper, state), record, state, _matmul_inputs(matmul_inputs))


def run_chunk(ir: dict, weights: Mapping[str, torch.Tensor], chunk: Mapping[str, torch.Tensor],
              hyper: Mapping[str, float], state: dict[str, torch.Tensor] | None = None, matmul_inputs: str = "float32"
              ) -> tuple[dict[str, torch.Tensor], list[float]]:
    """`weights`: params, plus the graph's consts if it has any. `state`: optimizer state by state_name, read and
    updated in place, so a caller can continue a round across calls (probe, then chunk); None starts from zeros.
    Returns the new params only."""
    validate_ir(ir)
    _matmul_inputs(matmul_inputs)
    state = {} if state is None else state
    consts = {i["state_dict"]: weights[i["state_dict"]] for i in ir["inputs"]
              if i["role"] == "const" and i["state_dict"] in weights}
    b = ir["batch_size"]
    names = [i["batch_name"] for i in ir["inputs"] if i["role"] == "batch"]
    if missing := [n for n in names if n not in chunk]:
        raise InputError(f"chunk: missing {missing}")
    rows = {chunk[n].shape[0] for n in names}
    if len(rows) != 1:
        raise InputError(f"chunk: batch tensors have different row counts {sorted(rows)}")
    (n_rows,) = rows
    if n_rows % b:
        raise InputError(f"chunk has {n_rows} rows, not a multiple of {b} (the batch size)")
    w, losses = {k: v for k, v in weights.items() if k not in consts}, []
    for i in range(n_rows // b):
        batch = {n: chunk[n][i * b:(i + 1) * b] for n in names}
        w, loss = _execute(ir, _bind(ir, {**w, **consts}, batch, hyper, state), None, state, matmul_inputs)
        losses.append(loss.item())
    return w, losses
