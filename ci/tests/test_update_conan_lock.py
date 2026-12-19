import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def git(repository, *arguments):
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def create_index(path):
    for recipe in ("dawn", "dxc", "imguizmo", "mcnopper-egl"):
        recipe_directory = path / "recipes" / recipe / "all"
        recipe_directory.mkdir(parents=True)
        (recipe_directory / "conanfile.py").write_text("# Test recipe\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    git(path, "config", "user.name", "VCL Tests")
    git(path, "config", "user.email", "vcl@example.invalid")
    git(path, "add", ".")
    git(path, "commit", "--quiet", "-m", "Index fixture")
    return git(path, "rev-parse", "HEAD")


def create_checkout(path, index_ref):
    script = path / "ci" / "update-conan-lock.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(ROOT / "ci" / "update-conan-lock.sh", script)
    (path / "ci" / "conan-index.ref").write_text(f"{index_ref}\n", encoding="utf-8")


def create_conan_stub(path):
    path.mkdir()
    conan = path / "conan"
    conan.write_text(
        """#!/usr/bin/env python3
import json

with open("conan.lock", "w") as lockfile:
    json.dump({
        "requires": [
            "dawn/159.0.8154#dawn-revision%1",
            "fmt/11.2.0#fmt-revision%2",
            "mcnopper-egl/1.0.19#egl-revision%3",
        ],
        "build_requires": ["dxc/1.9.2609#dxc-revision%4"],
        "python_requires": ["imguizmo/cci.20261010#imguizmo-revision%5"],
    }, lockfile)
""",
        encoding="utf-8",
    )
    conan.chmod(0o755)


def run_lock_script(checkout, index, bin_directory):
    environment = os.environ.copy()
    environment["PATH"] = f"{bin_directory}{os.pathsep}{environment['PATH']}"
    environment["VCL_CONAN_INDEX_DIR"] = str(index)
    return subprocess.run(
        ["bash", str(checkout / "ci" / "update-conan-lock.sh")],
        cwd=checkout,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )


class UpdateConanLockTest(unittest.TestCase):
    def test_index_recipes_are_locked_by_version_only(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            index = temporary_path / "index"
            index_ref = create_index(index)
            checkout = temporary_path / "checkout"
            create_checkout(checkout, index_ref)
            bin_directory = temporary_path / "bin"
            create_conan_stub(bin_directory)

            result = run_lock_script(checkout, index, bin_directory)

            self.assertEqual(result.returncode, 0, result.stderr)
            with (checkout / "conan.lock").open(encoding="utf-8") as lockfile:
                lock = json.load(lockfile)

        self.assertEqual(
            lock,
            {
                "requires": [
                    "dawn/159.0.8154",
                    "fmt/11.2.0#fmt-revision%2",
                    "mcnopper-egl/1.0.19",
                ],
                "build_requires": ["dxc/1.9.2609"],
                "python_requires": ["imguizmo/cci.20261010"],
            },
        )

    def test_rejects_index_checkout_that_does_not_match_pin(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            index = temporary_path / "index"
            pinned_ref = create_index(index)
            changed_recipe = index / "recipes" / "dawn" / "all" / "conanfile.py"
            changed_recipe.write_text("# Changed after the pin\n", encoding="utf-8")
            git(index, "add", ".")
            git(index, "commit", "--quiet", "-m", "Move index past the pin")
            checkout = temporary_path / "checkout"
            create_checkout(checkout, pinned_ref)
            bin_directory = temporary_path / "bin"
            create_conan_stub(bin_directory)

            result = run_lock_script(checkout, index, bin_directory)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn(pinned_ref, result.stderr)
            self.assertIn(str(index), result.stderr)

    def test_rejects_dirty_index_checkout(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            index = temporary_path / "index"
            pinned_ref = create_index(index)
            changed_recipe = index / "recipes" / "dawn" / "all" / "conanfile.py"
            changed_recipe.write_text("# Uncommitted recipe change\n", encoding="utf-8")
            checkout = temporary_path / "checkout"
            create_checkout(checkout, pinned_ref)
            bin_directory = temporary_path / "bin"
            create_conan_stub(bin_directory)

            result = run_lock_script(checkout, index, bin_directory)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn(pinned_ref, result.stderr)
            self.assertIn(str(index), result.stderr)


if __name__ == "__main__":
    unittest.main()
