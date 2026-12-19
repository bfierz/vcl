import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2]


class ConanRequirementTest(unittest.TestCase):
    def test_windows_egl_requires_exact_mcnopper_egl_version(self):
        recipe_class = runpy.run_path(str(ROOT / "conanfile.py"))["VclConan"]
        recipe = recipe_class()
        recipe.settings = SimpleNamespace(os="Windows")
        recipe.options.with_opengl = True
        recipe.options.with_egl = True
        recipe.options.build_tools = False
        recipe.options.build_tests = False
        recipe.options.build_benchmarks = False
        recipe.requires = Mock()

        recipe.requirements()

        recipe.requires.assert_any_call("mcnopper-egl/1.0.19")


if __name__ == "__main__":
    unittest.main()
