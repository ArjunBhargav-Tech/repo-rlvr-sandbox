import asyncio
import json
import re
from typing import Dict, List
from src.sandbox_pool import IsolatedSandboxPool


def extract_patches_from_completion(completion: str) -> Dict[str, str]:
    """Extracts all apply_patch JSON blocks from a multi-turn rollout transcript."""
    patches: Dict[str, str] = {}
    for match in re.finditer(r"\{.*?\}", completion, re.DOTALL):
        try:
            obj = json.loads(match.group(0))
            if obj.get("tool") == "apply_patch" and "path" in obj and "content" in obj:
                patches[obj["path"]] = obj["content"]
        except json.JSONDecodeError:
            continue
    return patches


def grpo_reward_func(completions: List[str], tasks: List[Dict], **kwargs) -> List[float]:
    """Synchronous bridge called by TRL GRPOTrainer to grade parallel rollouts."""
    pool = IsolatedSandboxPool(max_workers=32)

    async def _grade_batch():
        coros = []
        for comp, task in zip(completions, tasks):
            patches = extract_patches_from_completion(comp)
            if not patches:
                coros.append(asyncio.sleep(0, result=(-0.5, "NO_PATCH")))
            else:
                coros.append(pool.verify_patch(task["files"], patches, task["test_verifier"]))
        results = await asyncio.gather(*coros)
        return [r[0] for r in results]

    return asyncio.run(_grade_batch())
