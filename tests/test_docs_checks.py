from __future__ import annotations

import dataclasses
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
from collections.abc import Iterator
from typing import Any, NotRequired, TypedDict, overload

import pydantic
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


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
    page(doc_root, "reference/util", "- `unwrap_generator_exit`\n")
    errors = api.check(doc_root, ("ai.util", "ai.durable"))
    assert any(
        "missing __all__ or checked export manifest" in error
        for error in errors
    )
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
    doc_root: pathlib.Path,
) -> None:
    page(doc_root, "reference/util", "`merge`\n")
    (doc_root / "docs_exclusions.toml").write_text(
        '[exports]\n"ai.util" = ["merge"]\n'
    )
    assert any(
        "export manifest drift" in error
        for error in api.check(doc_root, ("ai.util",))
    )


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
