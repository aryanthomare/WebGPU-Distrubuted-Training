"""Check an IR dict against the Validation rules of spec/ir.md."""
import torch

ALLOWED_DTYPES = {"float32", "int32", "int64", "bool", "uint8"}
LINK_FIELDS = {"param": "state_dict", "batch": "batch_name", "hyper": "hyper_name",
               "const": "state_dict", "state": "state_name"}
V3_ROLES = ("const", "state")  # graph version 3


def resolve_op(op: str):
    """'aten.<op>.<overload>' -> the torch OpOverload. Raises ValueError if it doesn't exist. The one op outside
    `aten` is the dropout mask (graph version 4)."""
    if op == "wgdt.dropout_mask.default":
        import host.dropout  # noqa: F401  (registers torch.ops.wgdt.dropout_mask)
        return torch.ops.wgdt.dropout_mask.default
    try:
        ns, name, overload = op.split(".")
        if ns != "aten":
            raise ValueError
        return getattr(getattr(torch.ops.aten, name), overload)
    except (ValueError, AttributeError, RuntimeError):
        raise ValueError(f"unsupported op {op!r}") from None


class IRError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("invalid IR: " + "; ".join(problems))


def _refs(value):
    if isinstance(value, dict):
        if "ref" in value:
            yield value["ref"]
        else:
            for v in value.values():
                yield from _refs(v)
    elif isinstance(value, list):
        for v in value:
            yield from _refs(v)


def _check_tensor_meta(where: str, meta: dict, problems: list[str]) -> None:
    if meta.get("dtype") not in ALLOWED_DTYPES:
        problems.append(f"{where}: dtype {meta.get('dtype')!r} is not allowed")
    shape = meta.get("shape")
    if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) for d in shape):
        problems.append(f"{where}: shape {shape!r} must be a list of integers")


def validate_ir(ir: dict) -> None:
    p: list[str] = []
    if ir.get("format") != "wgdt-ir":
        p.append(f"format {ir.get('format')!r} is not 'wgdt-ir'")
    if ir.get("version") not in (2, 3, 4):
        p.append(f"unknown version {ir.get('version')!r}")

    defined: dict[str, dict] = {}
    links: set[tuple[str, str]] = set()
    for inp in ir.get("inputs", []):
        name = inp.get("name")
        role = inp.get("role")
        if role not in LINK_FIELDS:
            p.append(f"input {name}: unknown role {role!r}")
        else:
            if role in V3_ROLES and ir.get("version") == 2:
                p.append(f"input {name}: role {role!r} needs graph version 3")
            if role in ("hyper", "state") and inp.get("dtype") == "int32" and ir.get("version") != 4:
                p.append(f"input {name}: int32 {role} needs graph version 4")  # dropout's seed and step
            link = inp.get(LINK_FIELDS[role])
            if not isinstance(link, str):
                p.append(f"input {name}: role {role} needs a string {LINK_FIELDS[role]}")
            elif (LINK_FIELDS[role], link) in links:  # a const and a param share the weights set's names
                p.append(f"input {name}: duplicate {LINK_FIELDS[role]} {link!r}")
            else:
                links.add((LINK_FIELDS[role], link))
        if name in defined:
            p.append(f"duplicate name {name!r}")
        _check_tensor_meta(f"input {name}", inp, p)
        defined[name] = inp
        if inp.get("role") == "batch":
            shape = inp.get("shape") or [None]
            if shape[0] != ir.get("batch_size"):
                p.append(f"batch input {name}: first dimension {shape[0]} != batch_size {ir.get('batch_size')}")

    for node in ir.get("nodes", []):
        name = node.get("name")
        for r in _refs([node.get("args"), node.get("kwargs")]):
            if r not in defined:
                p.append(f"node {name}: unknown ref {r!r} (not an input or earlier node)")
        if ("out" in node) == ("outs" in node):
            p.append(f"node {name}: needs exactly one of out and outs")
            continue
        values = ([(o.get("name"), o) for o in node["outs"] if o is not None] if "outs" in node
                  else [(name, node["out"])])
        for value, meta in values:  # a multi-output node's own name is not a value
            if value in defined:
                p.append(f"duplicate name {value!r}")
            _check_tensor_meta(f"node {name} output {value}", meta, p)
            defined[value] = meta

    node_ops = sorted({n.get("op") for n in ir.get("nodes", [])})
    if ir.get("ops") != node_ops:
        p.append("ops list does not equal the sorted set of node ops")
    for op in node_ops:  # report every unsupported op at once, before anything runs
        try:
            resolve_op(op)
        except ValueError as e:
            p.append(str(e))

    outputs = ir.get("outputs", [])
    for o in outputs:
        if o.get("ref") not in defined:
            p.append(f"output: unknown ref {o.get('ref')!r}")
    for role in ("param", "state"):  # each is replaced by exactly one output of its role, same dtype and shape
        carried = {i["name"]: i for i in ir.get("inputs", []) if i.get("role") == role}
        replaced = [o.get("replaces") for o in outputs if o.get("role") == role]
        for name in carried:
            if replaced.count(name) != 1:
                p.append(f"{role} {name}: expected exactly one {role} output with replaces={name!r}, "
                         f"found {replaced.count(name)}")
        for o in outputs:
            if o.get("role") == role and o.get("replaces") in carried and o.get("ref") in defined:
                src, out = carried[o["replaces"]], defined[o["ref"]]
                if (src.get("dtype"), src.get("shape")) != (out.get("dtype"), out.get("shape")):
                    p.append(f"output {o['ref']}: dtype/shape differs from the {role} it replaces ({o['replaces']})")
    losses = [o for o in outputs if o.get("role") == "loss"]
    if len(losses) != 1:
        p.append(f"expected exactly one loss output, found {len(losses)}")
    elif losses[0].get("ref") in defined:
        meta = defined[losses[0]["ref"]]
        if (meta.get("dtype"), meta.get("shape")) != ("float32", []):
            p.append("loss output must be float32 with shape []")

    if p:
        raise IRError(p)
