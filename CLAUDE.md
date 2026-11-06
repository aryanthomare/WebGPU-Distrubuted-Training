# CLAUDE.md

Federated training of PyTorch models on browser GPUs (WebGPU) over the local network.
A Python host exports a training step as a graph plus weights, devices run N steps on their GPU, then send weights back for averaging.

## Current phase: design, not implementation
We are still pinning down the project. Don't write product code unless asked.
Work through the open questions in `docs/issues.md`, starting with the top-level ones (A–D).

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
