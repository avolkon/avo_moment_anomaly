#!/usr/bin/env python3
"""Валидация notebooks/avo_moment_anomaly_UCR_standalone.ipynb."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_SRC = ROOT / "notebooks" / "avo_moment_anomaly_UCR_standalone.ipynb"

FORBIDDEN = re.compile(
    r"(git\s+clone|\bfrom\s+src\.|\bimport\s+src\b|results/|avolkon|requirements\.txt)",
    re.IGNORECASE,
)

METRIC_EXPECT = {
    "panel_auc_pr_zs": 0.011508,
    "panel_auc_pr_ft": 0.012120,
    "panel_auc_pr_bb": 0.087013,
    "holm_ft_zs_delta": 0.000612,
    "holm_ft_bb_delta": -0.074893,
    "holm_p": 0.625,
    "auc_pr_198_ft": 0.021134,
    "auc_pr_198_zs": 0.013938,
    "checkpoint_a": 0.968910,
    "checkpoint_b": 0.921870,
    "checkpoint_c": 0.921957,
}


def _extract_code(nb_path: Path, out_py: Path) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    parts: list[str] = ["# standalone notebook code aggregate\n"]
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        parts.append(f"\n# --- cell {idx} ---\n")
        parts.append(src)
    out_py.write_text("\n".join(parts), encoding="utf-8")


def _grep_forbidden(nb_path: Path) -> list[str]:
    text = nb_path.read_text(encoding="utf-8")
    hits = []
    for m in FORBIDDEN.finditer(text):
        hits.append(m.group(0))
    return sorted(set(hits))


def _run_papermill(
    nb_path: Path,
    out_path: Path,
    env: dict[str, str],
    cwd: Path,
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        "-m",
        "papermill",
        str(nb_path),
        str(out_path),
        "-k",
        "python3",
    ]
    clean = {k: v for k, v in env.items() if k != "PYTHONPATH"}
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=clean,
        capture_output=True,
        text=True,
        timeout=3600,
    )


def _prepare_data_dir(manual: bool, *, from_repo: bool) -> Path:
    """Временный DATA_DIR: из репо только для manual/skip-network."""
    tmp = Path(tempfile.mkdtemp(prefix="standalone_data_"))
    if not from_repo:
        return tmp
    data_src = ROOT / "data" / "ucr_anomaly"
    dest = tmp / "ucr_anomaly"
    if data_src.is_dir():
        shutil.copytree(data_src, dest)
    out_src = (
        ROOT
        / "data"
        / "moment_tutorial"
        / "198_UCR_Anomaly_tiltAPB2_50000_124159_124985.out"
    )
    if out_src.is_file():
        out_d = tmp / "moment_tutorial"
        out_d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_src, out_d / out_src.name)
    if manual:
        (tmp / ".manual_mode").write_text("1", encoding="utf-8")
    return tmp


def main() -> int:
    """Копия ipynb вне репо, flake8, check_docs, papermill dry-run (2 сценария)."""
    if not NB_SRC.is_file():
        print("FAIL: нет", NB_SRC)
        return 1

    work = Path(tempfile.mkdtemp(prefix="standalone_nb_"))
    nb_copy = work / "standalone.ipynb"
    shutil.copy2(NB_SRC, nb_copy)

    hits = _grep_forbidden(nb_copy)
    if hits:
        print("FAIL: запрещённые строки:", hits)
        return 1
    print("OK: grep forbidden")

    nb = json.loads(nb_copy.read_text(encoding="utf-8"))
    flake_failed = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        cell_py = work / f"cell_{idx}.py"
        cell_py.write_text("".join(cell["source"]), encoding="utf-8")
        rc = subprocess.run(
            [
                sys.executable,
                "-m",
                "flake8",
                "--max-line-length=79",
                "--extend-ignore="
                "F821,F401,E402,F404,E401,F541,F841,"
                "E203,E303,E304,E305,E302,E225,E701,E702,E231,E226,F811",
                str(cell_py),
            ],
            capture_output=True,
            text=True,
        )
        if rc.returncode != 0:
            flake_failed.append((idx, rc.stdout[:800]))
    if flake_failed:
        print("FAIL: flake8 cells", len(flake_failed))
        for idx, msg in flake_failed[:8]:
            print(f"--- cell {idx} ---\n{msg}")
        return 1
    print("OK: flake8 cells")

    agg_py = work / "notebook_cells.py"
    _extract_code(nb_copy, agg_py)

    # check_docs: ячейки standalone
    sys.path.insert(0, str(ROOT))
    from scripts import check_docs as cd

    vios = cd.scan_notebook_file(nb_copy)
    if vios:
        print("FAIL: check_docs cells")
        for v in vios[:20]:
            print(v)
        return 1
    print("OK: check_docs cells")

    density_rc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import ast, io, tokenize, sys; "
            "from pathlib import Path; "
            "from scripts.comment_density import code_lines; "
            "p=Path(sys.argv[1]); src=p.read_text(encoding='utf-8'); "
            "t,com,code=code_lines(src); need=len(code)//10; "
            "bad=len(com)<need; print(f'code={len(code)} com={len(com)} need={need}'); "
            "sys.exit(1 if bad else 0)",
            str(agg_py),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if density_rc.returncode != 0:
        print("FAIL: comment_density cells", density_rc.stdout, density_rc.stderr)
        return 1
    print("OK: comment_density cells", density_rc.stdout.strip())

    scenarios = {
        "auto": {
            "STANDALONE_DRY_RUN": "1",
            "STANDALONE_SKIP_NETWORK": "0",
            "STANDALONE_FORCE_MANUAL": "0",
            "STANDALONE_SKIP_PIP": "1",
        },
        "manual": {
            "STANDALONE_DRY_RUN": "1",
            "STANDALONE_SKIP_NETWORK": "1",
            "STANDALONE_FORCE_MANUAL": "0",
            "STANDALONE_SKIP_PIP": "1",
        },
    }
    for name, extra in scenarios.items():
        data_dir = _prepare_data_dir(
            manual=(name == "manual"),
            from_repo=(name != "auto"),
        )
        env = os.environ.copy()
        env.update(extra)
        env["STANDALONE_DATA_DIR"] = str(data_dir)
        out_nb = work / f"out_{name}.ipynb"
        print(f"--- papermill scenario={name} ---")
        try:
            proc = _run_papermill(nb_copy, out_nb, env, work)
        except subprocess.TimeoutExpired:
            print(f"FAIL: papermill {name} timeout")
            return 1
        if proc.returncode != 0:
            print(proc.stdout[-4000:])
            print(proc.stderr[-4000:])
            print(f"FAIL: papermill {name} rc={proc.returncode}")
            return 1
        print(f"OK: papermill dry-run {name}")

    try:
        import torch

        has_gpu = torch.cuda.is_available()
    except ImportError:
        has_gpu = False
    if not has_gpu:
        print("GPU: нет — полный прогон метрик не выполнялся")
    else:
        print("GPU: есть — полный прогон не запускался в validate (dry-run only)")

    print("OK: validate_standalone_notebook")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())