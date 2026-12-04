from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import textwrap
import types
from collections.abc import Iterator
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    NotRequired,
    TypedDict,
    overload,
)

import pydantic
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FixtureRole = Literal["user", "agent"]
_FIXTURE_DEFAULT = object()


def load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


api = load_script("check_docs_api")
snippets = load_script("check_docs_snippets")
links = load_script("check_docs_links")


@pytest.fixture
def doc_root() -> Iterator[pathlib.Path]:
    # Keep all temporary fixture writes in this checkout, including in CI.
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=work) as directory:
            yield pathlib.Path(directory)
    finally:
        if not any(work.iterdir()):
            work.rmdir()


def page(root: pathlib.Path, slug: str, text: str) -> pathlib.Path:
    path: pathlib.Path = root / links.CONTENT / f"{slug}.mdx"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_baseline_phantom_and_export_omission(doc_root: pathlib.Path) -> None:
    page(
        doc_root,
        "reference/util",
        "Lifecycle helpers:\n\n- `unwrap_generator_exit`\n",
    )
    errors = api.check(doc_root, ("ai.util", "ai.durable"))
    assert any(
        "nonexistent documented symbol ai.util.unwrap_generator_exit" in error
        for error in errors
    )
    assert any(
        "ai.durable.DurableAgent: undocumented export" in error
        for error in errors
    )
    assert any(
        "ai.durable: missing module reference page" in error for error in errors
    )


@pytest.fixture
def export_module(
    doc_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Any:
    source = doc_root / "docs_fixture_exports.py"
    source.write_text("def available(): pass\ndef added(): pass\n")
    module: Any = types.ModuleType("docs_fixture_exports")
    module.__file__ = str(source)
    module.available = lambda: None
    module.added = lambda: None
    monkeypatch.setitem(sys.modules, module.__name__, module)
    page(doc_root, "reference/docs_fixture_exports", "`available` `added`\n")
    return module


def test_missing_export_manifest(
    doc_root: pathlib.Path, export_module: Any
) -> None:
    assert any(
        "missing __all__ or checked export manifest" in error
        for error in api.check(doc_root, (export_module.__name__,))
    )


def test_export_coverage_and_reasoned_exclusion(doc_root: pathlib.Path) -> None:
    page(doc_root, "reference/durable", "`DurableAgent`\n")
    assert api.check(doc_root, ("ai.durable",)) == [
        "ai.durable.Streamer: undocumented export"
    ]
    (doc_root / "docs_exclusions.toml").write_text(
        '[exclusions]\n"ai.durable.Streamer" = "Compatibility adapter tested '
        'elsewhere."\n'
    )
    assert api.check(doc_root, ("ai.durable",)) == []
    (doc_root / "docs_exclusions.toml").write_text(
        '[exclusions]\n"ai.durable.Streamer" = ""\n'
    )
    assert any(
        "needs a reason" in error
        for error in api.check(doc_root, ("ai.durable",))
    )


def test_export_manifest_cannot_silently_hide_new_names(
    doc_root: pathlib.Path, export_module: Any
) -> None:
    manifest = doc_root / "docs_exclusions.toml"
    manifest.write_text('[exports]\n"docs_fixture_exports" = ["available"]\n')
    assert any(
        "export manifest drift" in error
        for error in api.check(doc_root, (export_module.__name__,))
    )
    manifest.write_text(
        '[exports]\n"docs_fixture_exports" = ["available", "added"]\n'
    )
    assert api.check(doc_root, (export_module.__name__,)) == []
    # Adding __all__ takes precedence over the source manifest, as in PR 6.
    export_module.__all__ = ["available", "added"]
    manifest.write_text("")
    assert api.check(doc_root, (export_module.__name__,)) == []


def test_public_alias_resolution() -> None:
    import ai

    assert api.resolve("ai.messages.MessageBundle") is ai.messages.MessageBundle
    assert api.resolve("ai.get_provider") is ai.get_provider
    assert api.resolve("ai.Agent.run") is ai.Agent.run
    assert callable(api.resolve("ai.messages.FilePart.from_url"))
    assert callable(
        api.resolve("ai.providers.ai_gateway.GatewayProvider.aclose")
    )


@pytest.fixture
def contract_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    module: Any = types.ModuleType("docs_fixture")

    def call(value: int, /, *, limit: int = 3) -> str:
        return str(value)

    @dataclasses.dataclass
    class Record:
        value: int
        names: list[str] = dataclasses.field(default_factory=list)

    class Model(pydantic.BaseModel):
        value: int
        names: list[str] = pydantic.Field(default_factory=list)

    class Mapping(TypedDict):
        value: int
        note: NotRequired[str]

    class Methods:
        @classmethod
        def class_method(cls, value: int) -> int:
            return value

        @staticmethod
        def static_method(value: int) -> int:
            return value

        @property
        def value(self) -> int:
            return 1

    module.call = call
    module.Record = Record
    module.Model = Model
    module.Mapping = Mapping
    module.Methods = Methods

    @dataclasses.dataclass
    class AdvancedRecord:
        resume: dataclasses.InitVar[str | None] = None
        cwd: str = dataclasses.field(default_factory=os.getcwd)
        session: str = dataclasses.field(init=False, repr=False)
        version: ClassVar[int] = 1

    class WireModel(pydantic.BaseModel):
        role: FixtureRole
        values: Annotated[list[int], pydantic.Field(min_length=1)]
        payload: object = _FIXTURE_DEFAULT
        identifier: str = pydantic.Field(default_factory=lambda: "fixed")
        metadata: dict[str, str] | None = pydantic.Field(
            default=None, alias="providerMetadata"
        )
        required_alias: str = pydantic.Field(alias="wireName")

    module.AdvancedRecord = AdvancedRecord
    module.WireModel = WireModel

    @overload
    def overloaded(value: int) -> int: ...

    @overload
    def overloaded(value: str) -> str: ...

    def overloaded(value: int | str) -> int | str:
        return value

    module.overloaded = overloaded
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.mark.parametrize(
    "stub",
    [
        "def call(value: int, /, *, limit: int = 4) -> str: ...",
        "def call(value: int, *, limit: int = 3) -> str: ...",
        "def call(value: str, /, *, limit: int = 3) -> str: ...",
        "def call(value: int, /, *, limit: int = 3) -> int: ...",
        "def call(other: int, /, *, limit: int = 3) -> str: ...",
    ],
)
def test_wrong_signature_is_rejected(contract_module: Any, stub: str) -> None:
    assert (
        "signature mismatch"
        in api.check_contract("signature", "docs_fixture.call", stub)[0]
    )


def test_correct_signature(contract_module: Any) -> None:
    assert (
        api.check_contract(
            "signature",
            "docs_fixture.call",
            "def call(value: int, /, *, limit: int = 3) -> str: ...",
        )
        == []
    )


@pytest.mark.parametrize("kind", ["Record", "Model"])
@pytest.mark.parametrize(
    "factory", ["field", "dataclasses.field", "Field", "pydantic.Field"]
)
def test_factory_schema_spellings(
    contract_module: Any, kind: str, factory: str
) -> None:
    stub = (
        f"class {kind}:\n    value: int\n"
        f"    names: list[str] = {factory}(default_factory=list)\n"
    )
    assert api.check_contract("schema", f"docs_fixture.{kind}", stub) == []


@pytest.mark.parametrize(
    "stub",
    [
        "class Record:\n    value: int\n",
        "class Record:\n    value: str\n    names: "
        "list[str] = field(default_factory=list)\n",
        "class Record:\n    value: int\n    names: "
        "list[str] = field(default_factory=dict)\n",
        "class Record:\n    value: int\n    names: list[str] = []\n",
    ],
)
def test_wrong_schema_is_rejected(contract_module: Any, stub: str) -> None:
    assert (
        "schema mismatch"
        in api.check_contract("schema", "docs_fixture.Record", stub)[0]
    )


def test_typed_dict_schema(contract_module: Any) -> None:
    assert (
        api.check_contract(
            "schema",
            "docs_fixture.Mapping",
            "class Mapping:\n    value: int\n    note: NotRequired[str]\n",
        )
        == []
    )
    assert api.check_contract(
        "schema", "docs_fixture.Mapping", "class Mapping:\n    value: int\n"
    )


@pytest.mark.parametrize(
    "default", ["...", "Field(...)", "DEFAULT", "ai.DEFAULT"]
)
def test_opaque_signature_sentinel(contract_module: Any, default: str) -> None:
    import ai

    def sentinel(value: object = ai.DEFAULT) -> None:
        pass

    contract_module.sentinel = sentinel
    assert (
        api.check_contract(
            "signature",
            "docs_fixture.sentinel",
            f"def sentinel(value: object = {default}) -> None: ...",
        )
        == []
    )
    assert api.check_contract(
        "signature",
        "docs_fixture.call",
        "def call(value: int, /, *, limit: int = ...) -> str: ...",
    )


@pytest.mark.parametrize("factory", ["Field", "dataclasses.field"])
def test_factory_signature(contract_module: Any, factory: str) -> None:
    stub = (
        "def Record(value: int, "
        f"names: list[str] = {factory}(default_factory=list)) -> None: ..."
    )
    assert api.check_contract("signature", "docs_fixture.Record", stub) == []


@pytest.mark.parametrize("method", ["class_method", "static_method", "value"])
def test_method_contracts(contract_module: Any, method: str) -> None:
    args = "self" if method == "value" else "value: int"
    assert (
        api.check_contract(
            "signature",
            f"docs_fixture.Methods.{method}",
            f"def {method}({args}) -> int: ...",
        )
        == []
    )


def test_tagged_phantom_and_bad_python_fail(doc_root: pathlib.Path) -> None:
    page(
        doc_root,
        "reference/util",
        "```python signature=ai.util.unwrap_generator_exit\ndef "
        "unwrap_generator_exit(): "
        "...\n```\n```python schema=ai.messages.MessageBundle\nclass "
        "MessageBundle: (\n```\n",
    )
    errors = api.check(doc_root, ())
    assert len(errors) == 2
    assert all("cannot be verified" in error for error in errors)


@pytest.mark.parametrize(
    ("frontmatter", "diagnostic"),
    [
        ("", "missing YAML frontmatter"),
        ("---\ntitle: Example\n", "unclosed YAML frontmatter"),
        (
            "title: Example\ndescription: Example\nsummary: Example\n",
            "frontmatter type must be a non-empty string",
        ),
        (
            "title: Example\ndescription: Example\ntype: guide\n"
            "summary: Example\n",
            "frontmatter type must be reference",
        ),
        (
            "title: Example\ndescription: Example\ntype: reference\n",
            "frontmatter summary must be a non-empty string",
        ),
        (
            "description: Example\ntype: reference\nsummary: Example\n",
            "frontmatter title must be a non-empty string",
        ),
        (
            "title: Example\ntype: reference\nsummary: Example\n",
            "frontmatter description must be a non-empty string",
        ),
        (
            "title: ''\ndescription: null\ntype: reference\nsummary: Example\n",
            "frontmatter title must be a non-empty string",
        ),
        (
            "title: Example\ndescription: Example\ntype: reference\n"
            "summary: []\n",
            "frontmatter summary must be a non-empty string",
        ),
        (
            "title: Example\ndescription: Example\ntype: reference\n"
            "summary: Example\ntype: guide\n",
            "duplicate frontmatter type",
        ),
    ],
)
def test_frontmatter_defects_fail(
    doc_root: pathlib.Path, frontmatter: str, diagnostic: str
) -> None:
    text = frontmatter
    if frontmatter and not frontmatter.startswith("---"):
        text = f"---\n{frontmatter}---\n"
    path = page(doc_root, "reference/nested/test", text)
    assert any(
        str(path) in error and diagnostic in error
        for error in snippets.check(doc_root)
    )


def test_valid_frontmatter_is_accepted(doc_root: pathlib.Path) -> None:
    page(
        doc_root,
        "reference/nested/test",
        "---\ntitle: \"Example\"\ndescription: 'A description'\n"
        "type: reference # type\nsummary: >\n  A summary.\n---\n",
    )
    assert snippets.check(doc_root) == []


def test_offline_runnable_snippet() -> None:
    assert (
        snippets.check_text(
            "```python test\nimport ai\nassert ai.DEFAULT is not None\n```\n",
            pathlib.Path("test.mdx"),
        )
        == []
    )


@pytest.mark.parametrize(
    "source",
    [
        "raise ValueError('broken example')",
        "import socket; socket.create_connection(('127.0.0.1', 1))",
        "import os; assert os.environ['OPENAI_API_KEY']",
        "import subprocess; subprocess.run(['true'])",
    ],
)
def test_broken_network_or_credentialed_snippet_fails(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    assert any(
        "snippet exited" in error
        for error in snippets.check_text(
            f"```python test\n{source}\n```\n", pathlib.Path("test.mdx")
        )
    )


def test_snippet_timeout() -> None:
    errors = snippets.check_text(
        "```python test\nwhile True: pass\n```\n",
        pathlib.Path("test.mdx"),
        timeout=0.1,
    )
    assert "exceeded" in errors[0]


@pytest.mark.parametrize(
    ("text", "diagnostic"),
    [
        (
            "```python\nprint('unlabelled')\n```\n",
            "explicit fragment/illustrative label",
        ),
        ("# Body H1\n", "body H1"),
        ("Bad — prose\n", "em dash"),
        ("<Callout>Warning</Callout>\n", "raw capitalized JSX"),
        ('<Callout\n title="Warning">\n', "raw capitalized JSX"),
        ("```python tests\npass\n```\n", "unsupported Python fence"),
        ("```python test\npass\n", "unclosed code fence"),
    ],
)
def test_style_defects_fail(text: str, diagnostic: str) -> None:
    assert any(
        diagnostic in error
        for error in snippets.check_text(text, pathlib.Path("test.mdx"))
    )


@pytest.mark.parametrize("label", snippets.LABELS)
def test_explicit_fragment_and_contract_tags(label: str) -> None:
    text = (
        f"---\ntitle: Example\n---\n```python\n{label}\nunknown()\n```\n"
        "```python signature=ai.get_provider\ndef get_provider(): ...\n```\n"
    )
    assert snippets.check_text(text, pathlib.Path("test.mdx")) == []


def navigation(root: pathlib.Path, relative: str, pages: list[str]) -> None:
    path = root / links.CONTENT / relative / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pages": pages}))


def test_links_and_parent_index_registration(doc_root: pathlib.Path) -> None:
    page(
        doc_root,
        "reference/ai.providers/index",
        "[Other](/docs/basics/test#heading)\n",
    )
    page(doc_root, "basics/test", "[API](/docs/reference/ai.providers.md)\n")
    navigation(doc_root, "", ["reference", "basics"])
    navigation(doc_root, "reference", ["ai.providers"])
    navigation(doc_root, "basics", ["test"])
    assert links.check(doc_root) == []
    page(
        doc_root,
        "reference/ai.providers/index",
        "[External](https://vercel.com/docs/oidc)\n",
    )
    assert links.check(doc_root) == []
    page(
        doc_root,
        "reference/ai.providers/index",
        "[Bad](/docs/reference/missing)\n",
    )
    assert any(
        "broken internal link" in error for error in links.check(doc_root)
    )
    navigation(doc_root, "reference", [])
    assert any("not registered" in error for error in links.check(doc_root))


def test_missing_navigation_and_empty_trees_fail(
    doc_root: pathlib.Path,
) -> None:
    assert links.check(doc_root)
    assert snippets.check(doc_root)
    page(doc_root, "reference/test", "Text\n")
    assert any("invalid or missing" in error for error in links.check(doc_root))


def test_overload_contracts(contract_module: Any) -> None:
    stub = (
        "@overload\ndef overloaded(value: int) -> int: ...\n"
        "@overload\ndef overloaded(value: str) -> str: ...\n"
    )
    assert (
        api.check_contract("signature", "docs_fixture.overloaded", stub) == []
    )
    assert api.check_contract(
        "signature",
        "docs_fixture.overloaded",
        "@overload\ndef overloaded(value: str) -> int: ...\n",
    )


def test_opaque_factory_spelling(contract_module: Any) -> None:
    stub = (
        "class Record:\n    value: int\n"
        "    names: list[str] = Field(default_factory=...)\n"
    )
    assert api.check_contract("schema", "docs_fixture.Record", stub) == []


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("base.Provider[Any]", "ai.providers.base.Provider[Any]"),
        ("messages_.Message", "ai.types.messages.Message"),
        ("Mapping[str, str]", "collections.abc.Mapping[str, str]"),
        ("pydantic.BaseModel", "pydantic.main.BaseModel"),
        ("DataT_co", "~DataT_co"),
        ("Annotated[list[int], Field(min_length=1)]", "list[int]"),
    ],
)
def test_qualified_and_annotated_type_spellings(left: str, right: str) -> None:
    assert api.normalized(left) == api.normalized(right)
    assert api.normalized(left) != api.normalized("bytes")


def test_public_functions_win_over_submodules_and_fields_resolve() -> None:
    import ai
    import ai.telemetry.span

    assert api.resolve("ai.telemetry.span") is ai.telemetry.span
    assert callable(api.resolve("ai.telemetry.span"))
    assert api.resolve("ai.Model.protocol") is ai.Model.model_fields["protocol"]
    assert (
        api.resolve("ai.messages.FilePart.media_type")
        is ai.messages.FilePart.model_fields["media_type"]
    )
    assert not api.symbol_exists("ai.Model.nonexistent_field")


def test_c_wrapper_descriptor_signature() -> None:
    assert (
        api.check_contract(
            "signature",
            "ai.errors.AIError.__init__",
            "def __init__(self, /, *args, **kwargs): ...",
        )
        == []
    )


def test_classmethod_accepts_cls_or_bound_form(contract_module: Any) -> None:
    for args in ("cls, value: int", "value: int"):
        assert (
            api.check_contract(
                "signature",
                "docs_fixture.Methods.class_method",
                f"@classmethod\ndef class_method({args}) -> int: ...",
            )
            == []
        )
    assert api.check_contract(
        "signature",
        "docs_fixture.Methods.class_method",
        "def class_method(cls, value: str) -> int: ...",
    )


def test_source_initvar_classvar_and_dataclass_flags(
    contract_module: Any,
) -> None:
    stub = (
        "class AdvancedRecord:\n"
        "    resume: dataclasses.InitVar[str | None] = None\n"
        "    cwd: str = dataclasses.field(default_factory=os.getcwd)\n"
        "    session: str = dataclasses.field(init=False, repr=False)\n"
        "    version: ClassVar[int] = 1\n"
    )
    assert (
        api.check_contract("schema", "docs_fixture.AdvancedRecord", stub) == []
    )
    for old, new in (
        ("init=False", "init=True"),
        ("repr=False", "repr=True"),
        ("os.getcwd", "os.getpid"),
        ("InitVar[str | None]", "InitVar[int]"),
        ("ClassVar[int] = 1", "ClassVar[int] = 2"),
    ):
        assert api.check_contract(
            "schema", "docs_fixture.AdvancedRecord", stub.replace(old, new)
        )


def wire_schema() -> str:
    return (
        "class WireModel:\n"
        "    role: FixtureRole\n"
        "    values: Annotated[list[int], Field(min_length=1)]\n"
        "    payload: object = _FIXTURE_DEFAULT\n"
        '    identifier: str = Field(default_factory=lambda: "fixed")\n'
        "    metadata: dict[str, str] | None = Field(default=None, "
        'alias="providerMetadata")\n'
        '    required_alias: str = Field(alias="wireName")\n'
    )


def test_alias_expansion_lambda_factory_and_wire_aliases(
    contract_module: Any,
) -> None:
    assert (
        api.check_contract("schema", "docs_fixture.WireModel", wire_schema())
        == []
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("FixtureRole", "str"),
        ('lambda: "fixed"', 'lambda: "changed"'),
        ('alias="providerMetadata"', 'alias="wrongAlias"'),
        ('alias="wireName"', 'alias="missing"'),
        ("default=None", "default=3"),
        ("_FIXTURE_DEFAULT", "NONEXISTENT_DEFAULT"),
    ],
)
def test_source_schema_alternatives_still_reject_drift(
    contract_module: Any, old: str, new: str
) -> None:
    assert api.check_contract(
        "schema", "docs_fixture.WireModel", wire_schema().replace(old, new)
    )


def test_otel_keys_are_not_symbols_but_phantoms_still_fail(
    doc_root: pathlib.Path,
) -> None:
    page(
        doc_root,
        "reference/telemetry",
        "`ai.replay` `ai.hook.label` `ai.hook.type` `ai.hook.status`\n",
    )
    assert api.check(doc_root, ()) == []
    page(doc_root, "reference/telemetry", "`ai.telemetry.no_such_symbol`\n")
    assert any(
        "nonexistent documented symbol" in error
        for error in api.check(doc_root, ())
    )


def test_qualified_export_and_model_page_coverage(
    doc_root: pathlib.Path,
) -> None:
    import ai.models

    # No export may be omitted just because the canonical module spans pages.
    slugs = ("models", "params", "get-model", "experimental-generate", "index")
    for index, slug in enumerate(slugs):
        names = ai.models.__all__[index :: len(slugs)]
        page(
            doc_root,
            "reference/ai/" + slug,
            "\n".join(f"`ai.models.{name}`" for name in names),
        )
    assert api.check(doc_root, ("ai.models",)) == []
    page(doc_root, "reference/ai/get-model", "No exports here.\n")
    assert any(
        "undocumented export" in error
        for error in api.check(doc_root, ("ai.models",))
    )


def test_bare_phantom_check_is_namespace_and_section_scoped(
    doc_root: pathlib.Path,
) -> None:
    page(doc_root, "reference/tools", "## Public APIs\n\n- `no_such_tool`\n")
    assert any(
        "ai.tools.no_such_tool" in error
        for error in api.check(doc_root, ("ai.tools",))
    )
    text = "## ai.types.media\n\nURL helpers:\n\n- `is_url`\n"
    assert "ai.types.media.is_url" in api.prose_symbols(text, "ai.types")
    assert not api.prose_symbols("## Fields\n\n- `description`\n", "ai.tools")


def test_source_module_constant_default_is_checked() -> None:
    import ai

    model = ai.events.ModelEvent
    declarations = api.source_fields(model)
    stub = "class ModelEvent:\n" + textwrap.indent(
        "\n".join(
            ast.unparse(declarations[name]) for name in model.model_fields
        ),
        "    ",
    )
    assert "_DUMMY_MESSAGE" in stub
    assert api.check_contract("schema", "ai.events.ModelEvent", stub) == []
    assert api.check_contract(
        "schema", "ai.events.ModelEvent", stub.replace("_DUMMY_MESSAGE", "None")
    )
