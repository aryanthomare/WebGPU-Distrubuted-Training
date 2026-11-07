# CLAUDE.md

Federated training of PyTorch models on browser GPUs (WebGPU) over the local network.
A Python host exports a training step as a graph plus weights, devices run N steps on their GPU, then send weights back for averaging.

## Current phase: design done, implementation not started
Design questions for the proof of concept are answered and the three specs are written (`spec/`).
Next is build step 1 in `docs/plans.md` (M2 Exporter + M3 Reference interpreter, Python only).
Don't start product code until the user says to. Remaining items in `docs/issues.md` are later work or things to measure.

## Specs (the contracts modules implement)
- `spec/encoding.md`: tensor sets as bytes (dtypes, layout, deterministic encoding).
- `spec/ir.md`: the graph format the exporter writes and the runtimes run.
- `spec/protocol.md`: WebSocket messages, bulk endpoints, round flow, errors, timeouts.
A change to a spec is a design change: confirm it with the user and update the spec before the code.

## Docs (the source of truth for the project)
- `docs/plans.md`: vision, contracts, modules (M1–M11), build order, sub-projects, status checklist.
- `docs/assumptions.md`: **Decided** (user confirmed) vs **Assumed** (Claude's default, unconfirmed), plus research facts.
- `docs/issues.md`: open questions and risks.
- `docs/future.md`: ideas deliberately parked for later, each with why it was parked and what would bring it back.
  When the user sets an idea aside for later, add it here instead of dropping it.
- `docs/concepts.md`: plain explanations of core ideas (what a graph is, federated vs gradient averaging). Reference, not decisions.

Keep them in sync:
- When a question is answered, record it under Decided in assumptions.md and remove it from issues.md.
- When a new question or risk comes up, add it to issues.md.
- Never move an Assumed item to Decided without the user confirming it.
- Update the status checklist in plans.md when a milestone lands.
- The module list is open. A new module gets a row in plans.md (inputs → outputs, how it's tested alone)
  and a section in issues.md. Modules talk only through the contracts (IR, protocol, tensor encoding).

## Hard constraints (decided)
- Chrome only for now (laptops/desktops; phones later).
- Training runs on the GPU only. No CPU fallback; refuse devices that only have Chrome's software fallback adapter.
- PyTorch is the source of truth for the model. Direction is a general PyTorch → WebGPU path, not hand-written models.
- WebGPU needs a secure context: `localhost` works, `http://<LAN IP>` doesn't, so the LAN host serves HTTPS.


## Environment
Windows 11 dev machine (PowerShell + Git Bash), Node 20, Python 3.14. 
