import asyncio
import json
import os
import shutil
import tempfile
import uuid
from typing import Dict, Tuple


class IsolatedSandboxPool:
    """
    Bounded asyncio worker pool for executing multi-file repository rollouts
    and post-rollout hidden pytest verifiers without reward hacking.
    """

    def __init__(self, max_workers: int = 32, image: str = "rlvr-python-sandbox:latest", timeout: int = 15):
        self.semaphore = asyncio.Semaphore(max_workers)
        self.image = image
        self.timeout = timeout

    async def _run_cmd(self, cmd: list[str]) -> Tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
            return proc.returncode, stdout.decode("utf-8", errors="replace"), stderr.decode("utf-8", errors="replace")
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return -1, "", "TIMEOUT_EXCEEDED"

    async def verify_patch(self, files: Dict[str, str], patched_files: Dict[str, str], test_verifier: str) -> Tuple[float, str]:
        """
        Spins up a network-isolated, ephemeral container (--network none, --rm),
        writes the patched codebase, injects hidden test_verifier.py post-rollout,
        and returns deterministic reward.
        """
        async with self.semaphore:
            workspace = tempfile.mkdtemp(prefix=f"rlvr_{uuid.uuid4().hex[:8]}_")
            try:
                merged_files = {**files, **patched_files}
                for rel_path, content in merged_files.items():
                    safe_path = os.path.normpath(os.path.join(workspace, rel_path))
                    if not safe_path.startswith(workspace):
                        return -1.0, "PATH_TRAVERSAL_BLOCKED"
                    os.makedirs(os.path.dirname(safe_path), exist_ok=True)
                    with open(safe_path, "w", encoding="utf-8") as f:
                        f.write(content)

                # Inject hidden verifier strictly post-rollout to prevent reward hacking
                verifier_path = os.path.join(workspace, "test_verifier.py")
                with open(verifier_path, "w", encoding="utf-8") as f:
                    f.write(test_verifier)

                docker_cmd = [
                    "docker", "run", "--rm",
                    "--network", "none",
                    "--memory", "256m",
                    "--cpus", "0.5",
                    "-v", f"{workspace}:/workspace:ro",
                    self.image,
                    "pytest", "-q", "/workspace/test_verifier.py",
                ]
                code, out, err = await self._run_cmd(docker_cmd)
                if code == 0:
                    return 1.0, f"PASS\n{out}"
                if "SyntaxError" in out or "SyntaxError" in err:
                    return -0.5, f"SYNTAX_ERROR\n{out}\n{err}"
                return 0.0, f"FAIL\n{out}\n{err}"
            finally:
                shutil.rmtree(workspace, ignore_errors=True)
