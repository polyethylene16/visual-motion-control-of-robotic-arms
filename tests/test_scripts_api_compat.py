import ast
import pathlib
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


class ScriptsApiCompatTest(unittest.TestCase):
    def _iter_script_trees(self):
        for path in sorted(SCRIPTS_DIR.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            yield path, ast.parse(source, filename=str(path))

    def test_scripts_do_not_reference_removed_tool_coord_apis(self):
        banned_attrs = {"set_coord_sys", "get_coord_sys"}

        for path, tree in self._iter_script_trees():
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in banned_attrs:
                    self.fail(f"{path.name} still references removed API {node.attr}")

    def test_scripts_only_use_robot_move_and_wait_new_signature(self):
        for path, tree in self._iter_script_trees():
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr != "move_and_wait":
                    continue

                self.assertLessEqual(
                    len(node.args),
                    1,
                    f"{path.name} uses legacy move_and_wait positional arguments",
                )

                invalid_keywords = [
                    kw.arg for kw in node.keywords
                    if kw.arg is not None and kw.arg != "timeout"
                ]
                self.assertFalse(
                    invalid_keywords,
                    f"{path.name} uses unsupported move_and_wait keywords: {invalid_keywords}",
                )


if __name__ == "__main__":
    unittest.main()
