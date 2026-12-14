import argparse
import asyncio
import json
from src.sandbox_pool import IsolatedSandboxPool


async def verify_gold_solutions(tasks_path: str, workers: int):
    pool = IsolatedSandboxPool(max_workers=workers)
    with open(tasks_path, "r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]

    # Verify baseline buggy state fails as expected (sanity check)
    coros = [pool.verify_patch(t["files"], {}, t["test_verifier"]) for t in tasks]
    results = await asyncio.gather(*coros)
    buggy_passes = sum(1 for r, _ in results if r == 1.0)
    print(f"Loaded {len(tasks)} tasks | Unpatched failure check: {len(tasks) - buggy_passes}/{len(tasks)} failing as expected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    asyncio.run(verify_gold_solutions(args.tasks, args.workers))
