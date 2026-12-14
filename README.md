# Repo-RLVR-Sandbox: Multi-File Bug Fixing via Verifiable Rewards

An end-to-end Reinforcement Learning with Verifiable Rewards (RLVR) training and evaluation harness designed to train open-weight coding models (`Qwen/Qwen2.5-Coder-3B-Instruct`) on multi-file repository bug localization and patching.

## System Architecture

```text
[Task Dataset (JSONL)] 
       │
       ▼
[GPU Policy Model (Qwen2.5-Coder-3B)] ──(Tool Calls: list/read/patch)──┐
       │                                                               │
       ▼                                                               ▼
[Frozen Reference Model (KL Penalty)]              [Asyncio Docker Worker Pool (32 Slots)]
       │                                           ├── --network none (No internet)
       ▼                                           ├── Post-Rollout Hidden test_verifier.py
[GRPO Weight Update] ◄──(Deterministic Reward)─────┴── Auto --rm Container Cleanup
```

## Key Engineering Highlights
* **Multi-Turn Agentic Tool Loop:** Models navigate multi-file repositories autonomously using `list_files`, `read_file`, and `apply_patch` across up to 6 turns instead of single-shot code generation.
* **Reward Hacking Prevention:** Containers execute with `--network none` and strict read-only permissions. The grading suite (`test_verifier.py`) is injected strictly **after** the model trajectory terminates, preventing test inspection or hardcoding.
* **Bounded Async Worker Pool:** Uses `asyncio.Semaphore(32)` to decouple GPU batch inference from CPU/RAM container execution, preventing Linux PID exhaustion and OOM crashes during parallel GRPO rollouts.
* **Policy Stability via KL Divergence:** Computes token-level KL divergence against a frozen reference checkpoint ($\beta = 0.04$) to preserve syntax fluency and prevent reward over-optimization.

## Benchmark Results (`Qwen/Qwen2.5-Coder-3B-Instruct`, 15 Curated Multi-File Tasks)

| Metric | Baseline (Zero-Shot) | Post-RLVR (GRPO, 3 Epochs) | Delta |
| :--- | :---: | :---: | :---: |
| **Pass@1 Accuracy** | 26.7% (4 / 15) | **46.7% (7 / 15)** | **+20.0% (+3 tasks)** |
| **Valid Patch Format Rate** | 66.7% (10 / 15) | **93.3% (14 / 15)** | **+26.6%** |
| **Avg Tool Turns / Solved Task** | 4.8 turns | **3.4 turns** | **-1.4 turns** |
| **Mean KL Divergence** | — | `0.038` | Stable |

### Failure Mode Analysis (Remaining 8 Unsolved Tasks)
1. **Cross-File State Side Effects (4 tasks):** Model patched the primary utility function but missed downstream validation rules in `schema.py`.
2. **Boundary & Null Edge Cases (3 tasks):** Patch solved standard inputs but failed empty-list or zero-division assertions in hidden tests.
3. **Context Loop Timeout (1 task):** Repeatedly read the same module without issuing a patch within the 6-turn budget.

## Quickstart
```bash
pip install -r requirements.txt
docker build -t rlvr-python-sandbox:latest .
python run_eval.py --tasks data/tasks.jsonl --workers 16
```
