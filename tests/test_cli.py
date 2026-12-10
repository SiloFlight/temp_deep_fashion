"""The CLI runs in a fresh process, as it does for real: settings are read once at import."""
import subprocess
import sys

import pytest

from src.config import settings

def _cli(*args : str, results_dir) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "src.cli", "--results-dir", str(results_dir), *args],
                          capture_output=True, text=True, cwd=settings.REPO_ROOT, timeout=600)

def test_help(tmp_path):
    assert _cli("--help", results_dir=tmp_path).returncode == 0

def test_list_shows_runs_and_needs_winners_for_later_experiments(tmp_path):
    listed = _cli("list", results_dir=tmp_path)

    assert listed.returncode == 0, listed.stderr
    assert "r0" in listed.stdout and "missing" in listed.stdout
    #The schedule experiment needs the depth winner, so it is not listed yet
    assert "\nschedule\n" not in listed.stdout

    blocked = _cli("list", "schedule", results_dir=tmp_path)
    assert blocked.returncode != 0 and "select depth" in blocked.stderr

@pytest.mark.skipif(not (settings.DEEP_FASHION_DIR / "list_category_img.txt").exists(), reason="needs the DeepFashion dataset")
def test_dry_run_with_the_real_dataset(tmp_path):
    dry = _cli("train", "r0", "--dry-run", results_dir=tmp_path)

    assert dry.returncode == 0, dry.stderr
    assert "iterations over" in dry.stdout and not any(tmp_path.iterdir())
