"""保护三层之间的依赖方向，防止接口直接读写数据库。"""

import ast
import unittest
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    package = ".".join(path.parent.relative_to(ROOT).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield f"{source}.{alias.name}"


class ArchitectureTests(unittest.TestCase):
    def test_layer_dependencies(self):
        rules = {
            "controller": ("backend.repository", "backend.clients", "sqlite3", "pymilvus"),
            "service": ("backend.controller", "sqlite3", "pymilvus"),
            "repository": ("backend.controller", "backend.service", "backend.clients"),
        }
        for layer, forbidden in rules.items():
            files = list((ROOT / "backend" / layer).rglob("*.py"))
            self.assertGreater(len(files), 1)
            for path in files:
                with self.subTest(path=path.relative_to(ROOT)):
                    wrong = [name for name in imports(path)
                             if name.split(".")[0] == "server" or any(
                                 name == prefix or name.startswith(prefix + ".") for prefix in forbidden
                             )]
                    self.assertEqual(wrong, [])
