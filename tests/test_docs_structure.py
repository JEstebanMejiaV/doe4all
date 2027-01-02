"""Structure checks for the consolidated documentation.

The tests read committed files only. They use no network, no random state and
nothing under ``.kiro/``. Helpers and constants come first so later checks on
redirects, navigation, links, directives, counts, examples, relocations and
limitations can reuse them.
"""

from __future__ import annotations

import importlib
import pathlib
import posixpath
import re
import unicodedata

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MKDOCS = ROOT / "mkdocs.yml"
GITHUB_BLOB = "https://github.com/JEstebanMejiaV/doe4all/blob/main/"

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# Retired Public_URLs (docs-relative, POSIX) mapped to the marker target that
# the redirect stub must carry.
RETIRED: dict[str, str] = {
    "adaptive.md": "power.md#adaptive-power-simulation",
    "assurance.md": "power.md#predictive-assurance",
    "budget.md": "power.md#budget-optimization",
    "design_power.md": "power.md#power-for-designed-experiments",
    "measurement.md": "power.md#measurement-system-optimization",
    "returns.md": "power.md#investment-risk-and-information-value",
    "sensitivity.md": "power.md#joint-power-sensitivity",
    "planning_report.md": "design.md#planning-reports-and-decisions",
    "validation.md": "design.md#planning-validation-and-benchmarks",
    "causal.md": "advanced.md#staggered-adoption-difference-in-differences",
    "api/personal.md": "../personal.md#supported-symbols",
    "examples/adoption-report.md": "../notebooks/adoption-report.md",
    "engineering/api-matrix.md": (
        "quality-validation.md#public-api-and-compatibility-matrix"
    ),
    "engineering/api-boundary-validation.md": (
        "quality-validation.md#api-boundary-validation"
    ),
    "engineering/dependency-security.md": (
        "quality-validation.md#dependency-and-security-hygiene"
    ),
    "engineering/architecture-boundaries.md": (
        GITHUB_BLOB + "engineering-records/architecture-boundaries.md"
    ),
    "engineering/performance-and-resource-behavior.md": (
        GITHUB_BLOB + "engineering-records/performance-and-resource-behavior.md"
    ),
    "engineering/warnings-and-failures.md": (
        GITHUB_BLOB + "engineering-records/warnings-and-failures.md"
    ),
    "engineering/decisions/index.md": (
        GITHUB_BLOB + "engineering-records/decisions/index.md"
    ),
    "engineering/decisions/adr-001-architecture-boundaries.md": (
        GITHUB_BLOB + "engineering-records/decisions/adr-001-architecture-boundaries.md"
    ),
}

# Retired URLs that cannot carry a redirect (data files).
UNREDIRECTABLE: tuple[str, ...] = ("observational-validation.csv",)

# ``docs/api/sequential.md`` (v0.11.0) repeats ``::: doe4all.sequential`` with
# different member options for each section, so this target may repeat there only.
REPEATED_DIRECTIVES: frozenset[str] = frozenset({"doe4all.sequential"})

# Sequential pages from v0.11.0 are counted separately from the Personal,
# Professional and Advanced page bound.
SEQUENTIAL_USER_PAGES: frozenset[str] = frozenset(
    {"sequential.md", "examples/decision-rules.md"}
)

# Every ``:::`` target present before consolidation, recorded in the inventory.
EXPECTED_DIRECTIVES: tuple[str, ...] = (
    "doe4all.ab",
    "doe4all.adaptive",
    "doe4all.analysis",
    "doe4all.ancova",
    "doe4all.assurance",
    "doe4all.augment",
    "doe4all.budget",
    "doe4all.causal",
    "doe4all.design",
    "doe4all.design_power",
    "doe4all.economics",
    "doe4all.glm",
    "doe4all.inference",
    "doe4all.measurement",
    "doe4all.mixed",
    "doe4all.mixture",
    "doe4all.msa",
    "doe4all.nonparametric",
    "doe4all.observational",
    "doe4all.optimal",
    "doe4all.personal",
    "doe4all.planning",
    "doe4all.planning_report",
    "doe4all.plots",
    "doe4all.posthoc",
    "doe4all.power",
    "doe4all.report",
    "doe4all.returns",
    "doe4all.robust",
    "doe4all.selection",
    "doe4all.sensitivity",
    "doe4all.simulation",
    "doe4all.summary",
    "doe4all.target_trial",
    "doe4all.transform",
    "doe4all.validation",
)

# Full limitation sentences that only ``docs/limitations.md`` may hold.
SENTINELS: tuple[str, ...] = (
    "A missing experimental unit is a data-quality blocker.",
    "A fixed-horizon result does not become a valid sequential result by",
)

REDIRECT_MARKER = re.compile(r"^<!-- doe4all-redirect: (\S+) -->$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_LINE = re.compile(r"^\s*(```|~~~)")
NAV_PATH = re.compile(r"([\w./-]+\.(?:md|ipynb))\s*$")
MD_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
API_DIRECTIVE = re.compile(r"^\s*:::\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*$", re.M)

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def slugify(text: str) -> str:
    """Return the Python-Markdown ``toc`` slug of a heading text."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_]{1,2}(?=\S)([^*_]*?\S)[*_]{1,2}", r"\1", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def heading_texts(text: str) -> list[str]:
    """Return heading texts outside code fences, in document order."""
    headings: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_LINE.match(line):
            in_fence = not in_fence
            continue
        match = None if in_fence else HEADING.match(line)
        if match:
            headings.append(match.group(2))
    return headings


def heading_slugs(text: str) -> list[str]:
    """Return unique heading slugs, with MkDocs ``_1`` suffixes for repeats."""
    seen: dict[str, int] = {}
    slugs: list[str] = []
    for heading in heading_texts(text):
        base = slugify(heading)
        count = seen.get(base, 0)
        seen[base] = count + 1
        slugs.append(base if count == 0 else f"{base}_{count}")
    return slugs


def parse_marker(text: str) -> str | None:
    """Return the redirect target on the first line, or None."""
    lines = text.splitlines()
    if not lines:
        return None
    match = REDIRECT_MARKER.match(lines[0].strip())
    return match.group(1) if match else None


def is_external(target: str) -> bool:
    return re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) is not None


def built_url(page: str) -> str:
    """Return the built site path (no leading slash) for a docs-relative page."""
    if page.endswith(".md"):
        page = page[:-3]
    if page == "index":
        return ""
    if page.endswith("/index"):
        return page[: -len("index")]
    return page + "/"


def relative_meta_url(source: str, target: str, anchor: str = "") -> str:
    """Return the URL a stub at ``source`` must use to reach ``target``.

    Both arguments are docs-relative page paths. The result is relative to the
    built URL of ``source`` and keeps the optional anchor.
    """
    source_dir = built_url(source).rstrip("/")
    target_url = built_url(target)
    relative = posixpath.relpath(target_url.rstrip("/") or ".", source_dir or ".")
    relative = "./" if relative == "." else relative.rstrip("/") + "/"
    return relative + (f"#{anchor}" if anchor else "")


def resolve_built(source: str, url: str) -> str:
    """Resolve a relative built URL against the built URL of ``source``."""
    base = built_url(source).rstrip("/")
    joined = posixpath.normpath(posixpath.join(base or ".", url))
    joined = "" if joined == "." else joined + "/"
    return joined


def read_nav(config: pathlib.Path = MKDOCS) -> tuple[list[str], list[str]]:
    """Return ``(nav_paths, not_in_nav)`` from ``mkdocs.yml`` without MkDocs.

    ``nav_paths`` keeps one entry per nav line so duplicates stay visible.
    ``not_in_nav`` holds docs-relative paths without the leading slash.
    """
    nav: list[str] = []
    excluded: list[str] = []
    section = None
    for line in read_text(config).splitlines():
        if line.startswith("not_in_nav:"):
            section = "not_in_nav"
        elif line.startswith("nav:"):
            section = "nav"
        elif line and not line[0].isspace() and not line.startswith("#"):
            section = None
        elif section == "not_in_nav" and line.strip().startswith("/"):
            excluded.append(line.strip().lstrip("/"))
        elif section == "nav":
            match = NAV_PATH.search(line)
            if match:
                nav.append(match.group(1))
    return nav, excluded


def docs_markdown() -> list[pathlib.Path]:
    return sorted(DOCS.rglob("*.md"))


def docs_key(path: pathlib.Path) -> str:
    return path.relative_to(DOCS).as_posix()


def release_section(version: str) -> str:
    text = read_text(ROOT / "CHANGELOG.md")
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*$(.*?)(?=^## \[)", text, re.M | re.S
    )
    assert match, f"CHANGELOG.md has no [{version}] section"
    return match.group(1)


# --------------------------------------------------------------------------
# Helper sanity checks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("heading", "slug"),
    [
        ("Budget optimization", "budget-optimization"),
        (
            "`compare_options`: separate trial lists",
            "compare_options-separate-trial-lists",
        ),
        (
            "Staggered-adoption difference-in-differences",
            "staggered-adoption-difference-in-differences",
        ),
        ("1. Write the study brief", "1-write-the-study-brief"),
    ],
)
def test_slugify_matches_mkdocs_form(heading, slug):
    assert slugify(heading) == slug


def test_heading_slugs_suffix_repeats_and_skip_code_fences():
    text = "# A\n## Api\n```python\n# not a heading\n```\n## Api\n"
    assert heading_slugs(text) == ["a", "api", "api_1"]


def test_parse_marker_reads_only_the_first_line():
    assert parse_marker("<!-- doe4all-redirect: power.md#x -->\nbody") == "power.md#x"
    assert parse_marker("# Title\n<!-- doe4all-redirect: power.md -->") is None
    assert parse_marker("") is None


@pytest.mark.parametrize(
    ("page", "url"),
    [
        ("index.md", ""),
        ("power.md", "power/"),
        ("api/index.md", "api/"),
        ("engineering/quality-validation.md", "engineering/quality-validation/"),
    ],
)
def test_built_url(page, url):
    assert built_url(page) == url


def test_relative_meta_url_matches_published_stub_form():
    assert relative_meta_url("budget.md", "power.md", "budget-optimization") == (
        "../power/#budget-optimization"
    )
    assert resolve_built("budget.md", "../power/#x".split("#")[0]) == "power/"


def test_read_nav_finds_pages_and_stub_exclusions():
    nav, excluded = read_nav()
    assert "professional.md" in nav
    assert "budget.md" in excluded
    assert not set(nav) & set(excluded)


# --------------------------------------------------------------------------
# Example tests
# --------------------------------------------------------------------------

ENTRY_PAGE_HEADINGS = {
    "personal.md": ("input", "output", "assumptions", "limitations", "next step"),
    "professional.md": (
        "audience",
        "inputs",
        "outputs",
        "assumptions",
        "limitations",
        "next step",
    ),
    "advanced.md": ("audience", "inputs", "outputs", "limitations", "next step"),
}


@pytest.mark.parametrize("page", sorted(ENTRY_PAGE_HEADINGS))
def test_entry_pages_keep_required_headings(page):
    """Requirement 1.5: each entry page states its audience, I/O and limits."""
    headings = [h.lower() for h in heading_texts(read_text(DOCS / page))]
    missing = [
        word
        for word in ENTRY_PAGE_HEADINGS[page]
        if not any(word in heading for heading in headings)
    ]
    assert not missing, f"docs/{page} has no heading containing {missing}"


def test_quality_validation_holds_the_three_merged_sections():
    """Requirement 2.2."""
    headings = heading_texts(read_text(DOCS / "engineering" / "quality-validation.md"))
    for name in (
        "Public API and compatibility matrix",
        "API boundary validation",
        "Dependency and security hygiene",
    ):
        assert name in headings


def test_repository_map_lists_relocated_documents():
    """Requirement 2.4."""
    text = read_text(DOCS / "engineering" / "repository-map.md")
    for path in (
        "engineering-records/architecture-boundaries.md",
        "engineering-records/performance-and-resource-behavior.md",
        "engineering-records/warnings-and-failures.md",
        "engineering-records/decisions/index.md",
        "engineering-records/decisions/adr-001-architecture-boundaries.md",
        "docs/notebooks/observational-validation.csv",
        "docs/notebooks/adoption-report.md",
        "docs-consolidation-inventory.md",
    ):
        assert path in text, f"repository-map.md does not mention {path}"


README_LINKS = (
    "docs/design.md",
    "docs/analysis.md",
    "docs/power.md",
    "docs/quality.md",
    "docs/api/models.md",
    "docs/notebooks/index.md",
)


@pytest.mark.parametrize("target", README_LINKS)
def test_readme_links_resolve(target):
    """Requirement 4.3: the named README links point at existing files."""
    links = [
        link.split("#")[0] for link in MD_LINK.findall(read_text(ROOT / "README.md"))
    ]
    assert target in links, f"README.md no longer links to {target}"
    assert (ROOT / target).is_file()


@pytest.mark.parametrize(
    "section", ["Choose a starting point", "Modules", "Case studies"]
)
def test_readme_keeps_named_sections(section):
    """Requirement 8.1."""
    assert section in heading_texts(read_text(ROOT / "README.md"))


def test_docs_root_holds_no_csv():
    """Requirement 9.1."""
    assert sorted(p.name for p in DOCS.glob("*.csv")) == []


def test_changelog_release_names_the_consolidation():
    """Requirement 12.1. The consolidation ships in 0.11.1."""
    section = release_section("0.11.1").lower()
    for word in ("consolidat", "limitations.md", "engineering-records"):
        assert word in section, f"[0.11.1] does not mention {word!r}"
    for path in UNREDIRECTABLE:
        assert path in section, f"[0.11.1] does not mention {path}"


def test_inventory_lists_every_retired_page_and_unredirectable_url():
    """Requirements 12.2 and 4.4."""
    text = read_text(ROOT / "engineering-records" / "docs-consolidation-inventory.md")
    for key in (*RETIRED, *UNREDIRECTABLE):
        assert f"docs/{key}" in text, f"inventory does not list docs/{key}"


# Patch-release working records (port notes, gate report, maintainer checklist)
# are process records for one release and are not linked from CONTRIBUTING.md.
PATCH_RELEASE_RECORD_PREFIX = "release-0-11-1-"


def test_contributing_links_every_engineering_record():
    """Requirement 12.4."""
    text = read_text(ROOT / "CONTRIBUTING.md")
    records = sorted((ROOT / "engineering-records").rglob("*.md"))
    assert records
    for record in records:
        if record.name.startswith(PATCH_RELEASE_RECORD_PREFIX):
            continue
        relative = record.relative_to(ROOT).as_posix()
        assert f"({relative})" in text, f"CONTRIBUTING.md does not link {relative}"


# --------------------------------------------------------------------------
# Property 1: Every retired URL has a working redirect
# --------------------------------------------------------------------------

META_REFRESH = re.compile(r'^<meta http-equiv="refresh" content="0; url=(\S+)">$', re.M)


def stub_target_file(key: str, target: str) -> tuple[pathlib.Path, str, str]:
    """Return ``(file, docs_relative_page_or_url, anchor)`` for a stub target."""
    path, _, anchor = target.partition("#")
    if is_external(path):
        assert path.startswith(GITHUB_BLOB), f"docs/{key} targets {path}"
        return ROOT / path[len(GITHUB_BLOB) :], path, anchor
    page = posixpath.normpath(posixpath.join(posixpath.dirname(key), path))
    return DOCS / page, page, anchor


@pytest.mark.parametrize("key", sorted(RETIRED))
def test_retired_url_has_a_working_redirect(key):
    """Property 1: every retired URL has a working redirect.

    **Validates: Requirements 4.1, 4.4, 10.6**
    """
    stub = DOCS / key
    assert stub.is_file(), f"docs/{key} is missing, so its URL would break"
    text = read_text(stub)
    target = parse_marker(text)
    assert target == RETIRED[key], f"docs/{key} marker is {target!r}"

    destination, page, anchor = stub_target_file(key, target)
    assert destination.is_file(), f"docs/{key} targets missing {destination}"
    assert not parse_marker(read_text(destination)), f"docs/{key} chains redirects"
    if anchor:
        assert anchor in heading_slugs(
            read_text(destination)
        ), f"docs/{key} targets #{anchor}, which is not a heading of {page}"

    refresh = META_REFRESH.search(text)
    assert refresh, f"docs/{key} has no meta refresh line"
    if is_external(page):
        assert refresh.group(1) == target
    else:
        expected = relative_meta_url(key, page, anchor)
        assert refresh.group(1) == expected, f"docs/{key} refreshes to wrong URL"
        assert resolve_built(key, expected.split("#")[0]) == built_url(page)

    assert f"]({target})" in text, f"docs/{key} has no visible link to {target}"


@pytest.mark.parametrize("name", UNREDIRECTABLE)
def test_unredirectable_file_moved_and_is_not_served_at_old_url(name):
    """Requirement 4.4: the moved file exists and the old URL is gone."""
    assert not (DOCS / name).exists()
    assert (DOCS / "notebooks" / name).is_file()


# --------------------------------------------------------------------------
# Property 2: Stubs are out of the navigation and nothing else is orphaned
# --------------------------------------------------------------------------


def test_stubs_are_out_of_nav_and_every_other_page_is_in_nav_once():
    """Property 2: stubs are out of the navigation and nothing else is orphaned.

    **Validates: Requirements 4.5, 5.2, 5.4**
    """
    nav, excluded = read_nav()
    problems: list[str] = []

    duplicates = sorted({path for path in nav if nav.count(path) > 1})
    problems += [f"{path} appears more than once in nav" for path in duplicates]
    duplicates = sorted({path for path in excluded if excluded.count(path) > 1})
    problems += [f"{path} appears more than once in not_in_nav" for path in duplicates]

    stubs: set[str] = set()
    for page in docs_markdown():
        key = docs_key(page)
        is_stub = parse_marker(read_text(page)) is not None
        if is_stub:
            stubs.add(key)
            if key in nav:
                problems.append(f"stub {key} is in nav")
            if key not in excluded:
                problems.append(f"stub {key} is not listed in not_in_nav")
        elif key in excluded:
            problems.append(f"{key} is listed in not_in_nav but is not a stub")
        elif nav.count(key) != 1:
            problems.append(f"orphan page {key} is not in nav exactly once")

    for path in sorted(set(nav)):
        if not (DOCS / path).is_file():
            problems.append(f"nav lists missing file {path}")
    for path in sorted(set(excluded) - stubs):
        if not (DOCS / path).is_file():
            problems.append(f"not_in_nav lists missing file {path}")

    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------
# Property 3: Every relative link and anchor resolves
# --------------------------------------------------------------------------

INLINE_CODE = re.compile(r"`[^`\n]*`")


def markdown_links(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, target)`` for inline links outside code."""
    links: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE_LINE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            for target in MD_LINK.findall(INLINE_CODE.sub("", line)):
                links.append((number, target.strip("<>")))
    return links


def link_sources() -> list[pathlib.Path]:
    return [*docs_markdown(), ROOT / "README.md", ROOT / "CONTRIBUTING.md"]


def test_every_relative_link_and_anchor_resolves():
    """Property 3: every relative link and anchor resolves.

    **Validates: Requirements 3.4, 4.3, 8.2**
    """
    problems: list[str] = []
    for source in link_sources():
        label = source.relative_to(ROOT).as_posix()
        source_text = read_text(source)
        for number, target in markdown_links(source_text):
            if is_external(target):
                continue
            path, _, anchor = target.partition("#")
            destination = (source.parent / path).resolve() if path else source.resolve()
            where = f"{label}:{number} -> {target}"
            if not destination.exists():
                problems.append(f"{where}: file does not exist")
            elif anchor and destination.suffix == ".md":
                slugs = heading_slugs(read_text(destination))
                if anchor not in slugs:
                    problems.append(f"{where}: no heading with anchor #{anchor}")
    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------
# Property 4: API directives are preserved and unique
# --------------------------------------------------------------------------


def directive_locations() -> dict[str, list[str]]:
    """Map each ``:::`` target to the docs pages that hold it."""
    found: dict[str, list[str]] = {}
    for page in docs_markdown():
        for target in API_DIRECTIVE.findall(read_text(page)):
            found.setdefault(target, []).append(docs_key(page))
    return found


def resolve_symbol(target: str) -> object:
    """Import the longest module prefix of ``target`` and walk the attributes."""
    parts = target.split(".")
    for split in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        for name in parts[split:]:
            obj = getattr(obj, name)
        return obj
    raise ImportError(target)


def test_api_directives_are_preserved_unique_and_resolve():
    """Property 4: API directives are preserved and unique.

    **Validates: Requirements 1.3, 1.4, 6.1, 6.2**
    """
    found = directive_locations()
    problems: list[str] = []
    for target in EXPECTED_DIRECTIVES:
        pages = found.get(target, [])
        if len(pages) != 1:
            problems.append(f"::: {target} appears {len(pages)} times: {pages}")
    for target, pages in sorted(found.items()):
        if len(pages) > 1 and target not in REPEATED_DIRECTIVES:
            problems.append(f"::: {target} is duplicated in {pages}")
        try:
            resolve_symbol(target)
        except (ImportError, AttributeError) as error:
            problems.append(f"::: {target} does not resolve: {error!r}")
    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------
# Property 5: Published page counts stay within bounds
# --------------------------------------------------------------------------

ENGINEERING_PAGES = (
    "engineering/release-state.md",
    "engineering/repository-map.md",
    "engineering/quality-validation.md",
)
STUB_PAGE_MAX_LINES = 20


def test_published_page_counts_stay_within_bounds():
    """Property 5: published page counts stay within bounds.

    **Validates: Requirements 1.1, 1.2, 2.1**
    """
    nav, _ = read_nav()
    all_user_pages = {
        path
        for path in nav
        if path.endswith(".md")
        and not path.startswith(("api/", "engineering/", "notebooks/"))
    }
    assert SEQUENTIAL_USER_PAGES <= all_user_pages, "sequential pages left the nav"
    user_pages = sorted(all_user_pages - SEQUENTIAL_USER_PAGES)
    assert 12 <= len(user_pages) <= 15, f"{len(user_pages)} User_Pages: {user_pages}"

    published_engineering = sorted(
        {path for path in nav if path.startswith("engineering/")}
    )
    assert published_engineering == sorted(ENGINEERING_PAGES)

    stub_pages = []
    for page in sorted(DOCS.glob("*.md")):
        text = read_text(page)
        if parse_marker(text) is not None:
            continue
        if len(text.splitlines()) <= STUB_PAGE_MAX_LINES and API_DIRECTIVE.search(text):
            stub_pages.append(docs_key(page))
    assert not stub_pages, f"Stub_Pages remain: {stub_pages}"


# --------------------------------------------------------------------------
# Property 6: Runnable examples are not lost
# --------------------------------------------------------------------------

PYTHON_FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)

# Python fences across docs/**/*.md and README.md before consolidation,
# recorded in engineering-records/docs-consolidation-inventory.md.
BASELINE_PYTHON_FENCES = 96

# Minimum fences each destination page must hold: its own pre-change count plus
# the fences of the pages folded into it (inventory baselines).
MIN_FENCES_BY_PAGE: dict[str, int] = {
    "power.md": 9 + 7,  # adaptive, assurance, budget, design_power, measurement,
    # returns and sensitivity carried one block each
    "design.md": 9 + 1 + 1,  # planning_report and validation
    "advanced.md": 5 + 4,  # causal
    "personal.md": 5 + 1,  # api/personal.md example
}


def python_fence_count(path: pathlib.Path) -> int:
    return len(PYTHON_FENCE.findall(read_text(path)))


def test_runnable_examples_are_not_lost():
    """Property 6: runnable examples are not lost.

    Every page that absorbed retired pages keeps their Python fences, redirect
    stubs hold none, and the corpus total does not fall below the baseline.
    ``tests/test_docs.py`` runs every remaining fence.

    **Validates: Requirements 3.3, 10.4**
    """
    problems: list[str] = []
    for page, minimum in MIN_FENCES_BY_PAGE.items():
        count = python_fence_count(DOCS / page)
        if count < minimum:
            problems.append(
                f"docs/{page} has {count} Python fences, expected {minimum}"
            )
    for key in RETIRED:
        count = python_fence_count(DOCS / key)
        if count:
            problems.append(f"redirect stub docs/{key} holds {count} Python fences")
    total = sum(
        python_fence_count(path) for path in [*docs_markdown(), ROOT / "README.md"]
    )
    if total < BASELINE_PYTHON_FENCES:
        problems.append(
            f"{total} Python fences in docs and README, baseline is "
            f"{BASELINE_PYTHON_FENCES}"
        )
    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------
# Property 7: Relocated files keep their contents and leave no stale reference
# --------------------------------------------------------------------------

# SHA-256 of each relocated file with CRLF folded to LF, taken from the blobs
# committed before the move (git blob ids 168d4cba... and 0993f865...).
RELOCATED: dict[str, tuple[str, str]] = {
    # old docs-relative path: (new docs-relative path, sha256 of contents)
    "observational-validation.csv": (
        "notebooks/observational-validation.csv",
        "cdd3522c1e0b1913b3016fa2781c5ccb4cbcf63ac80d25c965b5f4bc69d23964",
    ),
    "examples/adoption-report.md": (
        "notebooks/adoption-report.md",
        "a89d7b5b488a75c1046d1059c4fb9d06f65779e801287a57e54d816d7325b9b9",
    ),
}

# Spellings of the old locations. A bare ``adoption-report.md`` is the file name
# that the example writes, so only path forms count as stale.
STALE_REFERENCE = re.compile(
    r"docs/observational-validation\.csv"
    r"|docs/examples/adoption-report\.md"
    r"|(?<![\w.-])examples/adoption-report\.md"
    r"|\.\./observational-validation\.csv"
    r"|\"docs\"\s*/\s*\"(?:observational-validation\.csv|examples)\""
)
# ``observational-validation.csv`` is a sibling link only inside docs/notebooks.
OLD_SIBLING_LINK = re.compile(r"\]\(observational-validation\.csv\)")
# Link that resolves in the built site from notebooks/07-observational-study/.
NOTEBOOK_CSV_LINK = "](../observational-validation.csv)"

SCANNED_SUFFIXES = {".md", ".py", ".yml", ".yaml", ".toml", ".ipynb", ".txt", ".cfg"}
SKIPPED_DIRS = {
    ".git",
    ".kiro",
    ".hypothesis",
    ".cache",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    "__pycache__",
    "site",
    "dist",
    "node_modules",
}
THIS_FILE = pathlib.Path(__file__).resolve()


def scanned_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for path in sorted(ROOT.rglob("*")):
        parts = path.relative_to(ROOT).parts
        if any(part in SKIPPED_DIRS or part.endswith(".egg-info") for part in parts):
            continue
        if path.is_file() and path.suffix in SCANNED_SUFFIXES:
            files.append(path)
    return files


def may_name_old_paths(path: pathlib.Path) -> bool:
    """Return True for files that may name a retired path by design."""
    relative = path.relative_to(ROOT).as_posix()
    if path.resolve() == THIS_FILE:
        return True
    # mkdocs.yml lists the stub in not_in_nav; the repository map and the
    # inventory record where each file moved from.
    if relative in {
        "CHANGELOG.md",
        "mkdocs.yml",
        "docs/engineering/repository-map.md",
        "engineering-records/docs-consolidation-inventory.md",
        "engineering-records/release-0-11-1-port-notes.md",
    }:
        return True
    return path.suffix == ".md" and parse_marker(read_text(path)) is not None


def normalized_sha256(path: pathlib.Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@pytest.mark.parametrize("old", sorted(RELOCATED))
def test_relocated_file_keeps_contents_at_new_path(old):
    """Property 7: the old path is empty and the new path is byte-identical.

    **Validates: Requirements 9.1, 9.3, 9.4**
    """
    new, digest = RELOCATED[old]
    assert not (DOCS / old).exists() or old.endswith(".md"), f"docs/{old} remains"
    assert (DOCS / new).is_file(), f"docs/{new} is missing"
    assert normalized_sha256(DOCS / new) == digest, f"docs/{new} contents changed"
    if old.endswith(".md"):
        assert parse_marker(read_text(DOCS / old)), f"docs/{old} is not a stub"


def test_relocated_files_are_referenced_at_new_paths_and_leave_no_stale_reference():
    """Property 7: every reference uses the new path.

    **Validates: Requirements 9.2, 9.3**
    """
    problems: list[str] = []
    for path in scanned_files():
        if may_name_old_paths(path):
            continue
        label = path.relative_to(ROOT).as_posix()
        text = read_text(path)
        # mkdocs-jupyter renders each notebook to notebooks/<name>/index.html,
        # so the notebook link must climb one level to reach the CSV.
        notebook_file = label.startswith(("docs/notebooks/", "tools/notebooks/src/"))
        if notebook_file:
            text = text.replace(NOTEBOOK_CSV_LINK, "")
        for match in STALE_REFERENCE.finditer(text):
            problems.append(f"{label} mentions old path {match.group(0)!r}")
        sibling_ok = notebook_file
        if not sibling_ok and OLD_SIBLING_LINK.search(text):
            problems.append(f"{label} links the CSV without its notebooks/ directory")

    required = {
        "docs/observational.md": (
            "(notebooks/observational-validation.csv)",
            "--output docs/notebooks/observational-validation.csv",
            "(notebooks/adoption-report.md)",
        ),
        "tools/notebooks/src/07-observational-study.py": (NOTEBOOK_CSV_LINK,),
        "docs/notebooks/07-observational-study.ipynb": (NOTEBOOK_CSV_LINK,),
        "tests/test_target_trial.py": ('"notebooks" / "observational-validation.csv"',),
        "mkdocs.yml": ("notebooks/adoption-report.md",),
    }
    for label, snippets in required.items():
        text = read_text(ROOT / label)
        problems += [f"{label} lacks {s!r}" for s in snippets if s not in text]

    assert not problems, "\n".join(problems)


# --------------------------------------------------------------------------
# Property 9: The limitations page is the single full statement
# --------------------------------------------------------------------------


def squash(text: str) -> str:
    """Collapse whitespace so wrapped sentences compare equal."""
    return " ".join(text.split())


def test_limitations_page_is_the_single_full_statement():
    """Property 9: the limitations page is the single full statement.

    Each sentinel sentence appears on ``docs/limitations.md`` and in no other
    docs page or the README, except redirect stubs.

    **Validates: Requirements 7.1, 7.2, 7.5, 7.6, 10.6**
    """
    canonical = DOCS / "limitations.md"
    problems: list[str] = []
    canonical_text = squash(read_text(canonical))
    for sentinel in SENTINELS:
        if squash(sentinel) not in canonical_text:
            problems.append(f"docs/limitations.md lacks {sentinel!r}")
        for page in [*docs_markdown(), ROOT / "README.md"]:
            if page == canonical:
                continue
            text = read_text(page)
            if parse_marker(text) is not None:
                continue
            if squash(sentinel) in squash(text):
                label = page.relative_to(ROOT).as_posix()
                problems.append(f"{label} repeats {sentinel!r}")
    assert not problems, "\n".join(problems)
