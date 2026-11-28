# SPDX-License-Identifier: Elastic-2.0
"""sportspicker_ai is what runs outside the VPC, where no database is
reachable: it must never import the database or SportsPicker's domain."""
import ast
from pathlib import Path

FORBIDDEN = {"sportspicker_domain", "sqlalchemy", "asyncpg", "alembic"}
PACKAGE = Path(__file__).resolve().parent.parent / "sportspicker_ai"


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_nothing_imports_the_database_or_the_domain():
    files = list(PACKAGE.rglob("*.py"))
    assert files
    for path in files:
        assert not _imports(path) & FORBIDDEN, path
