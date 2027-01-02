"""Check package import direction and calculation ownership boundaries.

The checker is intentionally static and dependency-free.  It parses imports and
module-level definitions under ``doe4all/`` without importing the package, so it
can run during a clean checkout before optional dependencies are installed.
"""

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = _REPOSITORY_ROOT / "doe4all"

# These modules are public compatibility paths.  They may point only at their
# canonical module and must not acquire implementation code of their own.
COMPATIBILITY_TARGETS = {
    "doe4all.cases": "doe4all.data",
    "doe4all.reporting": "doe4all.report",
}

# Reporting and presentation modules consume calculated result objects.  They
# may depend on public domains and private helpers, but not on compatibility
# paths.
REPORT_MODULES = frozenset(
    {
        "doe4all.report",
        "doe4all.planning_report",
        "doe4all.plots",
    }
)

KNOWN_DEPENDENCY_CYCLES = frozenset(
    {
        frozenset(
            {
                "doe4all.personal.analysis",
                "doe4all.personal.plans",
            }
        )
    }
)

# Existing repeated helper names are a review baseline.  The checker fails if a
# new location appears or an existing location changes.  This makes an
# intentional extraction a visible architecture change instead of silently
# adding a second calculation path.
KNOWN_DUPLICATE_SYMBOLS = {
    "_default_formula": frozenset({"doe4all.planning", "doe4all.report"}),
    "_factor_names": frozenset({"doe4all.audit", "doe4all.design"}),
    "_groups": frozenset(
        {"doe4all.analysis", "doe4all.nonparametric", "doe4all.posthoc"}
    ),
    "_interval": frozenset({"doe4all.interpretation", "doe4all.observational"}),
    "_metrics": frozenset({"doe4all.optimal", "doe4all.planning"}),
    "_nonnegative": frozenset(
        {"doe4all.ab", "doe4all.economics", "doe4all.observational"}
    ),
    "_wilson": frozenset(
        {
            "doe4all.ab",
            "doe4all.personal.analysis",
            "doe4all.simulation",
        }
    ),
    "how_many_trials": frozenset(
        {"doe4all.personal.simple", "doe4all.personal.sizing"}
    ),
}


@dataclass(frozen=True)
class DuplicateDefinition:
    """A repeated module-level symbol that needs an ownership review."""

    name: str
    modules: tuple[str, ...]


def _module_name(path: Path, package_root: Path) -> str:
    relative = path.relative_to(package_root).with_suffix("")
    if relative.name == "__init__":
        parts = relative.parts[:-1]
    else:
        parts = relative.parts
    return ".".join((package_root.name, *parts))


def package_modules(package_root: Path = PACKAGE_ROOT) -> frozenset[str]:
    """Return importable module names below ``package_root``."""

    return frozenset(
        _module_name(path, package_root)
        for path in package_root.rglob("*.py")
        if path.name == "__init__.py" or path.stem != "__init__"
    )


def _relative_base(
    current: str, level: int, module: str | None, is_package: bool
) -> str | None:
    if level == 0:
        return module
    current_parts = current.split(".")
    package_parts = current_parts if is_package else current_parts[:-1]
    if level > len(package_parts):
        return None
    base_parts = package_parts[: len(package_parts) - level + 1]
    if module:
        base_parts.extend(module.split("."))
    return ".".join(base_parts)


def _internal_import_target(
    base: str, imported: str, modules: frozenset[str]
) -> str | None:
    candidate = f"{base}.{imported}" if base else imported
    if candidate in modules:
        return candidate
    if base in modules:
        return base
    return None


def build_import_graph(
    package_root: Path = PACKAGE_ROOT,
) -> dict[str, set[str]]:
    """Build a deterministic static graph of internal package imports.

    Imports nested in functions are included.  Imports guarded by
    ``TYPE_CHECKING`` are excluded because they do not create a runtime
    dependency cycle.  A dynamic import cannot be proven safe by this checker
    and remains outside
    its scope; public dynamic loading should have a focused test.
    """

    modules = package_modules(package_root)
    graph: dict[str, set[str]] = {module: set() for module in modules}
    for path in sorted(package_root.rglob("*.py")):
        current = _module_name(path, package_root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        is_package = path.name == "__init__.py"
        type_checking_nodes: set[int] = set()
        for candidate in ast.walk(tree):
            if (
                isinstance(candidate, ast.If)
                and isinstance(candidate.test, ast.Name)
                and candidate.test.id == "TYPE_CHECKING"
            ):
                type_checking_nodes.update(id(child) for child in ast.walk(candidate))
        for node in ast.walk(tree):
            if id(node) in type_checking_nodes:
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules:
                        graph[current].add(alias.name)
                    else:
                        candidates = [
                            module
                            for module in modules
                            if module.startswith(alias.name + ".")
                        ]
                        if candidates:
                            graph[current].add(sorted(candidates)[0])
            elif isinstance(node, ast.ImportFrom):
                base = _relative_base(
                    current, node.level, node.module, is_package=is_package
                )
                if base is None:
                    continue
                for alias in node.names:
                    target = _internal_import_target(base, alias.name, modules)
                    if target is not None:
                        graph[current].add(target)
    return {module: graph[module] for module in sorted(graph)}


def find_dependency_cycles(
    graph: Mapping[str, Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    """Return strongly connected components containing an import cycle."""

    # Tarjan's algorithm keeps this check dependency-free and deterministic.
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[tuple[str, ...]] = []

    def visit(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for target in sorted(graph.get(node, ())):
            if target not in indices:
                visit(target)
                lowlinks[node] = min(lowlinks[node], lowlinks[target])
            elif target in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[target])

        if lowlinks[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            component_tuple = tuple(sorted(component))
            if len(component_tuple) > 1 or component_tuple[0] in set(
                graph.get(component_tuple[0], ())
            ):
                components.append(component_tuple)

    for node in sorted(graph):
        if node not in indices:
            visit(node)
    return tuple(sorted(components))


def unexpected_dependency_cycles(
    graph: Mapping[str, Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    """Return cycles outside the reviewed compatibility baseline."""

    return tuple(
        cycle
        for cycle in find_dependency_cycles(graph)
        if frozenset(cycle) not in KNOWN_DEPENDENCY_CYCLES
    )


def classify_module(module: str) -> str:
    """Classify a package module for boundary checks and documentation."""

    if module == "doe4all":
        return "facade"
    if module in COMPATIBILITY_TARGETS:
        return "compatibility"
    if module in REPORT_MODULES:
        return "reports"
    if module.split(".")[1].startswith("_"):
        return "shared-private"
    return "public-domain"


def find_boundary_violations(
    graph: Mapping[str, Iterable[str]],
) -> tuple[str, ...]:
    """Return import-direction violations in a package graph."""

    violations: list[str] = []
    for source in sorted(graph):
        source_layer = classify_module(source)
        targets = set(graph.get(source, ()))
        if source_layer == "shared-private":
            forbidden = sorted(
                target
                for target in targets
                if classify_module(target) != "shared-private"
            )
            for target in forbidden:
                violations.append(f"shared helper {source} imports non-helper {target}")
        elif source_layer == "compatibility":
            expected = COMPATIBILITY_TARGETS[source]
            if expected not in targets:
                violations.append(
                    f"compatibility module {source} must import {expected}"
                )
            for target in sorted(targets - {expected}):
                violations.append(
                    f"compatibility module {source} imports {target}; "
                    f"only {expected} is allowed"
                )
        elif source_layer not in {"facade", "compatibility"}:
            for target in sorted(targets):
                if classify_module(target) == "compatibility":
                    violations.append(
                        f"{source} imports compatibility module {target}; "
                        "use its canonical module instead"
                    )
    return tuple(violations)


def _top_level_definitions(
    package_root: Path = PACKAGE_ROOT,
) -> dict[str, frozenset[str]]:
    definitions: defaultdict[str, set[str]] = defaultdict(set)
    for path in sorted(package_root.rglob("*.py")):
        module = _module_name(path, package_root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                definitions[node.name].add(module)
    return {name: frozenset(modules) for name, modules in definitions.items()}


def duplicate_definitions(
    definitions: Mapping[str, Iterable[str]],
) -> tuple[DuplicateDefinition, ...]:
    """Return symbols defined at module scope in more than one module."""

    duplicates = []
    for name, modules in definitions.items():
        locations = tuple(sorted(set(modules)))
        if len(locations) > 1:
            duplicates.append(DuplicateDefinition(name, locations))
    return tuple(sorted(duplicates, key=lambda item: item.name))


def find_duplicate_calculation_paths(
    package_root: Path = PACKAGE_ROOT,
) -> tuple[str, ...]:
    """Return new or changed repeated top-level calculation definitions.

    The existing repeated helpers are a reviewed baseline.  A new repeated
    symbol, or a changed location for an existing symbol, requires an explicit
    ownership decision and a canonical implementation before it can merge.
    """

    unexpected: list[str] = []
    for duplicate in duplicate_definitions(_top_level_definitions(package_root)):
        expected = KNOWN_DUPLICATE_SYMBOLS.get(duplicate.name)
        observed = frozenset(duplicate.modules)
        if expected != observed:
            if expected is None:
                unexpected.append(
                    f"duplicate top-level symbol {duplicate.name}: "
                    f"{', '.join(duplicate.modules)}"
                )
            else:
                unexpected.append(
                    f"duplicate symbol {duplicate.name} changed from "
                    f"{', '.join(sorted(expected))} to {', '.join(duplicate.modules)}"
                )
    return tuple(sorted(unexpected))


def find_compatibility_violations(
    package_root: Path = PACKAGE_ROOT,
    graph: Mapping[str, Iterable[str]] | None = None,
) -> tuple[str, ...]:
    """Ensure compatibility modules only re-export canonical modules."""

    graph = build_import_graph(package_root) if graph is None else graph
    violations: list[str] = []
    for module, target in COMPATIBILITY_TARGETS.items():
        if module not in graph:
            violations.append(f"missing compatibility module {module}")
            continue
        if target not in graph[module]:
            violations.append(f"{module} does not import canonical module {target}")
        path = package_root.joinpath(*module.split(".")[1:]).with_suffix(".py")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if definitions:
            violations.append(
                f"compatibility module {module} defines implementation symbols: "
                + ", ".join(sorted(definitions))
            )
    return tuple(sorted(violations))


def check_architecture(package_root: Path = PACKAGE_ROOT) -> tuple[str, ...]:
    """Run all architecture checks and return deterministic error messages."""

    graph = build_import_graph(package_root)
    errors: list[str] = []
    for cycle in unexpected_dependency_cycles(graph):
        errors.append("dependency cycle: " + " -> ".join((*cycle, cycle[0])))
    errors.extend(find_boundary_violations(graph))
    errors.extend(find_compatibility_violations(package_root, graph))
    errors.extend(find_duplicate_calculation_paths(package_root))
    return tuple(sorted(errors))


def format_import_map(graph: Mapping[str, Iterable[str]]) -> str:
    """Format the internal import graph for review and architecture docs."""

    lines = []
    for source in sorted(graph):
        targets = sorted(graph.get(source, ()))
        if targets:
            lines.append(f"{source} -> {', '.join(targets)}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-map", action="store_true", help="print the deterministic import map"
    )
    args = parser.parse_args()
    graph = build_import_graph()
    if args.show_map:
        print(format_import_map(graph))
    errors = check_architecture()
    if errors:
        print("Architecture check failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(
        "Architecture check passed: no new cycles, boundary violations, or duplicate paths."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
