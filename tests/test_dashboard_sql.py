"""The SQL in dashboard/store.py: every query parses as PostgreSQL, and every table, view and alias.column it names exists in db/schema.

This is a static check (no database needed). scripts/check_dashboard_queries.py runs the same queries against a real database.
"""
import ast
import re
from pathlib import Path

import pytest

pglast = pytest.importorskip("pglast")
from pglast import ast as pa  # noqa: E402
from pglast.visitors import Visitor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "dashboard" / "store.py"
SCHEMA = sorted((ROOT / "db" / "schema").glob("*.sql"))


# --------------------------------------------------------------------------- the queries of store.py
def _module_strings(tree) -> dict:
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            out[n.targets[0].id] = n.value.value
    return out


def _render(node, consts):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.value.id in consts:
                parts.append(consts[v.value.id])
            else:
                return None
        return "".join(parts)
    return None


def store_queries() -> list[tuple[str, str]]:
    tree = ast.parse(STORE.read_text(encoding="utf-8"))
    consts = _module_strings(tree)
    found = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for call in [c for c in ast.walk(fn) if isinstance(c, ast.Call) and c.args
                     and ((isinstance(c.func, ast.Name) and c.func.id == "q") or (isinstance(c.func, ast.Attribute) and c.func.attr == "execute"))]:
            sql = _render(call.args[0], consts)
            if sql is not None:
                found.append((fn.name, sql))
    return found


def to_postgres(sql: str) -> str:
    return re.sub(r"%s", "$1", sql.replace("%%", "%"))


QUERIES = store_queries()


def test_found_the_queries():
    names = {n for n, _ in QUERIES}
    assert len(QUERIES) >= 20
    for fn in ("district_table", "district_shapes", "audit_rows", "verdict_detail", "evidence_trail", "eval_predictions", "jjas_all", "crop_rows"):
        assert fn in names, fn


@pytest.mark.parametrize("name,sql", QUERIES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(QUERIES)])
def test_query_parses(name, sql):
    assert pglast.parse_sql(to_postgres(sql))


def test_queries_are_read_only():
    for name, sql in QUERIES:
        assert re.match(r"\s*(WITH|SELECT)\b", sql, re.I), name
        assert not re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE)\b", sql, re.I), name


# --------------------------------------------------------------------------- what the schema defines
def _select_columns(select) -> set | None:
    """Output column names of a SELECT; None when it cannot be known (SELECT *)."""
    if select is None or not hasattr(select, "targetList"):
        return None
    if select.larg is not None:                       # UNION and friends: columns of the left branch
        return _select_columns(select.larg)
    cols = set()
    for t in select.targetList or ():
        if t.name:
            cols.add(t.name)
        elif isinstance(t.val, pa.ColumnRef):
            last = t.val.fields[-1]
            if isinstance(last, pa.A_Star):
                return None
            cols.add(last.sval)
        elif isinstance(t.val, pa.FuncCall):
            cols.add(t.val.funcname[-1].sval)
    return cols


def schema_columns() -> dict[str, set | None]:
    rels: dict[str, set | None] = {}
    for f in SCHEMA:
        for raw in pglast.parse_sql(f.read_text(encoding="utf-8")):
            s = raw.stmt
            if isinstance(s, pa.CreateStmt):
                rels[s.relation.relname] = {e.colname for e in s.tableElts if isinstance(e, pa.ColumnDef)}
            elif isinstance(s, pa.ViewStmt):
                rels[s.view.relname] = _select_columns(s.query)
            elif isinstance(s, pa.CreateTableAsStmt):
                rels[s.into.rel.relname] = _select_columns(s.query)
    return rels


SCHEMA_RELS = schema_columns()


class Scan(Visitor):
    def __init__(self):
        super().__init__()
        self.ctes, self.rels, self.alias, self.refs = set(), set(), {}, []

    def visit_CommonTableExpr(self, ancestors, node):
        self.ctes.add(node.ctename)

    def visit_RangeVar(self, ancestors, node):
        self.rels.add(node.relname)
        self.alias.setdefault(node.alias.aliasname if node.alias else node.relname, set()).add(node.relname)

    def visit_ColumnRef(self, ancestors, node):
        f = node.fields
        if len(f) == 2 and all(isinstance(x, pa.String) for x in f):
            self.refs.append((f[0].sval, f[1].sval))


def scan(sql):
    sc = Scan()
    sc(pglast.parse_sql(to_postgres(sql)))
    return sc


def test_schema_was_read():
    for r in ("claim", "verdict", "evidence", "district_result", "v_district_map", "v_claim_detail", "v_run_summary", "mv_jjas_rainfall", "answer_key"):
        assert r in SCHEMA_RELS, r


@pytest.mark.parametrize("name,sql", QUERIES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(QUERIES)])
def test_tables_and_views_exist(name, sql):
    sc = scan(sql)
    missing = {r for r in sc.rels if r not in SCHEMA_RELS and r not in sc.ctes}
    assert not missing, f"{name}: not defined in db/schema: {sorted(missing)}"


@pytest.mark.parametrize("name,sql", QUERIES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(QUERIES)])
def test_alias_dot_column_exists(name, sql):
    sc = scan(sql)
    bad = []
    for alias, col in sc.refs:
        rels = sc.alias.get(alias)
        if not rels or any(r in sc.ctes for r in rels):
            continue                                   # a CTE or a sub-select alias: not checked
        known = [SCHEMA_RELS.get(r) for r in rels if r in SCHEMA_RELS]
        if known and all(k is not None for k in known) and not any(col in k for k in known):
            bad.append(f"{alias}.{col}")
    assert not bad, f"{name}: columns not found in the schema: {bad}"
