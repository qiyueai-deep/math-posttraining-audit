"""PyCharm 右键入口：在真实 Qwen3-0.6B 权重上跑 CPU pilot。

自动挑一个能 import torch/transformers/peft/trl/datasets 的解释器，再用子进程执行
`python -m src.model.pilot`。候选顺序：

    1. 环境变量 MATH_PYTHON 指定的解释器
    2. 当前解释器
    3. micromamba 环境与 codex runtime 里带 torch 的解释器

依赖目录只在解释器自身缺包时才会被加进 PYTHONPATH（只读引用，不修改原项目）：

    环境变量 MATH_PYTHON_DEPS > 旧项目目录下的 .python-deps > 项目根下的 .python-deps

这只跑缩减规模的 pilot，规模写在 configs/model_pilot.yaml。
完整 256-token 协议仍需 GPU，9 个 model_stage 指标保持 pending。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.core.results import resolve_legacy_root  # noqa: E402

PROBE = "import torch, transformers, peft, trl, datasets"
PY312_CANDIDATES = [
    Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime"
    / "dependencies" / "python" / "python.exe",
    Path.home() / ".cache" / "codex-runtimes"
    / "codex-primary-runtime.previous-bb757e04-2db3-4d08-be14-ed358004f9cf"
    / "dependencies" / "python" / "python.exe",
]


def deps_candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("MATH_PYTHON_DEPS")
    if env:
        out.append(Path(env))
    out.append(resolve_legacy_root(ROOT) / ".python-deps")
    out.append(ROOT / ".python-deps")
    return [p for p in out if p.is_dir()]


def python_candidates() -> list[str]:
    out: list[str] = []
    env = os.environ.get("MATH_PYTHON")
    if env:
        out.append(env)
    out.append(sys.executable)
    envs = Path.home() / ".ai-navigator" / "micromamba" / "envs"
    if envs.is_dir():
        out.extend(sorted(str(p) for p in envs.glob("*/python.exe")))
    out.extend(str(p) for p in PY312_CANDIDATES)
    seen, uniq = set(), []
    for p in out:
        if p and p not in seen and Path(p).is_file():
            seen.add(p)
            uniq.append(p)
    return uniq


def _env_with(deps: Path | None) -> dict:
    env = dict(os.environ)
    if deps is not None:
        old = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(deps) + (os.pathsep + old if old else "")
    return env


def _works(py: str, deps: Path | None) -> bool:
    try:
        probe = subprocess.run([py, "-c", PROBE], env=_env_with(deps), cwd=ROOT,
                               capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def find_python() -> tuple[list[str], dict, Path | None]:
    deps_list = deps_candidates()
    checked: list[str] = []
    for py in python_candidates():
        for deps in [None, *deps_list]:
            checked.append(py + (f"  (+{deps})" if deps else ""))
            if _works(py, deps):
                return [py, "-m", "src.model.pilot", "--config",
                        "configs/model_pilot.yaml"], _env_with(deps), deps
    raise SystemExit(
        "找不到能加载 torch/transformers/peft/trl/datasets 的解释器。已检查：\n  "
        + "\n  ".join(checked)
        + "\n可用环境变量指定: MATH_PYTHON=<python.exe>  MATH_PYTHON_DEPS=<依赖目录>"
        + "\n或执行: pip install -r requirements.txt")


def main() -> int:
    cmd, env, deps = find_python()
    print("=" * 78)
    print("Qwen3-0.6B 权重层 CPU pilot（缩减协议，不是正式评测）")
    print("解释器:", cmd[0])
    print("配置  :", ROOT / "configs" / "model_pilot.yaml")
    print("依赖  :", deps if deps is not None else "解释器自带 site-packages")
    print("预计  : 8 到 12 分钟，进度会逐条打印")
    print("=" * 78, flush=True)
    return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
