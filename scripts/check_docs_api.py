"""Check public export coverage and tagged API contracts."""

from __future__ import annotations

import argparse
import ast
import collections.abc
import contextlib
import dataclasses
import importlib
import inspect
import pathlib
import re
import sys
import textwrap
import tomllib
import typing
import warnings
from typing import Any

ParameterShape = tuple[str, str, str, str]
SignatureShape = tuple[str, tuple[ParameterShape, ...], str]
LiveParameterShape = tuple[str, str, set[str], set[str]]
LiveSignatureShape = tuple[set[str], tuple[LiveParameterShape, ...], set[str]]

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = pathlib.Path("docs/ai-python/content/docs/reference")
MODULES = (
    "ai",
    "ai.agents",
    "ai.durable",
    "ai.errors",
    "ai.external",
    "ai.mcp",
    "ai.messages",
    "ai.events",
    "ai.models",
    "ai.ops",
    "ai.ops.experimental",
    "ai.providers",
    "ai.providers.ai_gateway",
    "ai.providers.openai",
    "ai.providers.anthropic",
    "ai.providers.typesafe",
    "ai.providers.xai",
    "ai.telemetry",
    "ai.testing",
    "ai.tools",
    "ai.types",
    "ai.ui.ai_sdk",
    "ai.util",
)


async def _async_cm_sample() -> collections.abc.AsyncIterator[None]:
    yield


_ASYNC_CM_CODE = getattr(
    contextlib.asynccontextmanager(_async_cm_sample), "__code__", None
)


def fences(text: str) -> list[tuple[int, str, str]]:
    """Parse Markdown fenced code blocks using the snippet checker's rules."""
    blocks: list[tuple[int, str, str]] = []
    fence: tuple[str, str] | None = None
    code: list[str] = []
    start = 0
    frontmatter = text.startswith("---\n")
    for line_no, line in enumerate(text.splitlines(), 1):
        if line_no == 1 and frontmatter:
            continue
        if frontmatter:
            if line == "---":
                frontmatter = False
            continue
        marker = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence:
            if (
                marker
                and marker[1][0] == fence[0][0]
                and len(marker[1]) >= len(fence[0])
                and not marker[2].strip()
            ):
                blocks.append((start, fence[1], "\n".join(code) + "\n"))
                fence = None
                code = []
            else:
                code.append(line)
            continue
        if marker:
            fence = (marker[1], marker[2].strip())
            start = line_no
    return blocks


def resolve(name: str) -> Any:
    """Prefer public attributes over same-named implementation modules."""
    parts = name.split(".")
    obj = importlib.import_module(parts[0])
    for part in parts[1:]:
        with warnings.catch_warnings(
            action="ignore", category=DeprecationWarning
        ):
            try:
                obj = getattr(obj, part)
                continue
            except AttributeError:
                pass
        if inspect.ismodule(obj):
            requested = f"{obj.__name__}.{part}"
            try:
                obj = importlib.import_module(requested)
                continue
            except ModuleNotFoundError as exc:
                if exc.name != requested and not requested.startswith(
                    f"{exc.name}."
                ):
                    raise
        else:
            # Pydantic removes field attributes from the class namespace.
            for attribute in (
                "model_fields",
                "__dataclass_fields__",
                "__annotations__",
            ):
                fields = getattr(obj, attribute, {})
                if part in fields:
                    obj = fields[part]
                    break
            else:
                raise AttributeError(f"{name}: no public attribute {part}")
            continue
        raise AttributeError(f"{name}: no public attribute {part}")
    return obj


class CanonicalExpression(ast.NodeTransformer):
    """Compare source spellings, not private module paths or typing metadata."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.Name:  # noqa: N802
        return ast.Name(
            id="field" if node.attr in {"Field", "field"} else node.attr
        )

    def visit_Name(self, node: ast.Name) -> ast.Name:  # noqa: N802
        return ast.Name(id="field" if node.id == "Field" else node.id)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:  # noqa: N802
        transformed = self.generic_visit(node)
        assert isinstance(transformed, ast.Subscript)
        node = transformed
        if isinstance(node.value, ast.Name) and node.value.id == "Annotated":
            return (
                node.slice.elts[0]
                if isinstance(node.slice, ast.Tuple)
                else node.slice
            )
        return node


def normalized(value: str) -> str:
    """Normalize type qualifiers, strings, TypeVars, and metadata."""
    value = re.sub(r"(?<!\w)~(?=\w)", "", value)
    try:
        node = ast.parse(value, mode="eval").body
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return normalized(node.value)
        return ast.dump(
            CanonicalExpression().visit(node), include_attributes=False
        )
    except SyntaxError:
        return value


def source_tree(obj: Any) -> ast.Module | None:
    """Read SDK declarations without evaluating documentation expressions."""
    try:
        return ast.parse(textwrap.dedent(inspect.getsource(obj)))
    except (OSError, TypeError, SyntaxError):
        return None


def source_fields(obj: Any) -> dict[str, ast.AnnAssign]:
    result = {}
    for base in reversed(getattr(obj, "__mro__", ())):
        tree = source_tree(base)
        if tree and isinstance(tree.body[0], ast.ClassDef):
            result.update(
                {
                    node.target.id: node
                    for node in tree.body[0].body
                    if isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                }
            )
    return result


def annotation(value: object) -> str:
    if value is inspect.Signature.empty:
        return ""
    if isinstance(value, str):
        return normalized(value)
    return normalized(inspect.formatannotation(value))


def expression(node: ast.expr | None) -> str:
    return normalized(ast.unparse(node)) if node is not None else ""


def signature_kind(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if any(
        expression(decorator) == normalized("asynccontextmanager")
        for decorator in node.decorator_list
    ):
        return (
            "asynccontextmanager"
            if isinstance(node, ast.AsyncFunctionDef)
            else "invalid"
        )
    return "async" if isinstance(node, ast.AsyncFunctionDef) else "sync"


def live_kinds(obj: Any) -> set[str]:
    if inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj):
        return {"async"}
    func = getattr(obj, "__func__", obj)
    if (
        callable(func)
        and _ASYNC_CM_CODE is not None
        and getattr(func, "__code__", None) is _ASYNC_CM_CODE
        and inspect.isasyncgenfunction(inspect.unwrap(func))
    ):
        return {"sync", "asynccontextmanager"}
    return {"sync"}


def signature_shape(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> SignatureShape:
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    result = []
    for index, (arg, default) in enumerate(
        zip(positional, defaults, strict=True)
    ):
        kind = (
            "POSITIONAL_ONLY"
            if index < len(args.posonlyargs)
            else "POSITIONAL_OR_KEYWORD"
        )
        result.append(
            (arg.arg, kind, expression(arg.annotation), expression(default))
        )
    if args.vararg:
        result.append(
            (
                args.vararg.arg,
                "VAR_POSITIONAL",
                expression(args.vararg.annotation),
                "",
            )
        )
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        result.append(
            (
                arg.arg,
                "KEYWORD_ONLY",
                expression(arg.annotation),
                expression(default),
            )
        )
    if args.kwarg:
        result.append(
            (
                args.kwarg.arg,
                "VAR_KEYWORD",
                expression(args.kwarg.annotation),
                "",
            )
        )
    return signature_kind(node), tuple(result), expression(node.returns)


def default_options(value: object, factory: object = None) -> set[str]:
    """Allow valid stub spelling for factories and opaque sentinel objects."""
    if factory is not None:
        name = getattr(factory, "__name__", repr(factory))
        return {
            normalized(f"field(default_factory={name})"),
            normalized("field(default_factory=...)"),
        }
    if value is inspect.Parameter.empty or value is dataclasses.MISSING:
        return {""}
    result = {normalized(repr(value))}
    try:
        ast.literal_eval(repr(value))
    except (ValueError, SyntaxError):
        result.update({normalized("..."), normalized("Field(...)")})
        # Named SDK sentinel spellings are preferable to ellipses.
        import_ai = importlib.import_module("ai")
        for name in ("DEFAULT", "UNSET", "RANDOM", "GLOBAL"):
            if value is getattr(import_ai, name, None):
                result.update({normalized(name), normalized("ai." + name)})
    return result


def live_signature(obj: Any) -> LiveSignatureShape:
    if isinstance(obj, property):
        obj = obj.fget
    sig = inspect.signature(obj)
    factories = {}
    declarations = source_fields(obj)
    source_parameters = {}
    source_returns = set()
    tree = source_tree(obj)
    if tree and isinstance(
        tree.body[0], ast.FunctionDef | ast.AsyncFunctionDef
    ):
        _, params, returns = signature_shape(tree.body[0])
        source_parameters = {param[0]: param for param in params}
        source_returns.add(returns)
    if dataclasses.is_dataclass(obj):
        factories = {
            field.name: field.default_factory
            for field in dataclasses.fields(obj)
            if field.default_factory is not dataclasses.MISSING
        }
    elif hasattr(obj, "model_fields"):
        factories = {
            name: field.default_factory
            for name, field in obj.model_fields.items()
            if field.default_factory is not None
        }
    parameters = []
    for param in sig.parameters.values():
        annotations = {annotation(param.annotation)}
        defaults = default_options(param.default, factories.get(param.name))
        if param.name in source_parameters:
            source = source_parameters[param.name]
            annotations.add(source[2])
            defaults.add(source[3])
        if param.name in declarations:
            declaration = declarations[param.name]
            annotations.add(expression(declaration.annotation))
            defaults.add(expression(declaration.value))
        parameters.append((param.name, param.kind.name, annotations, defaults))
    return (
        live_kinds(obj),
        tuple(parameters),
        {annotation(sig.return_annotation)} | source_returns,
    )


def signatures_match(
    documented: SignatureShape, runtime: LiveSignatureShape
) -> bool:
    kind, params, returns = documented
    live_kind, live_params, live_returns = runtime
    return (
        kind in live_kind
        and returns in live_returns
        and len(params) == len(live_params)
        and all(
            doc[:2] == live[:2] and doc[2] in live[2] and doc[3] in live[3]
            for doc, live in zip(params, live_params, strict=True)
        )
    )


def schema_default_matches(
    node: ast.expr | None, field: Any, source: ast.AnnAssign | None
) -> bool:
    """Validate effective defaults and supplied alias/init/repr declarations."""
    required = (
        field.is_required()
        if hasattr(field, "is_required")
        else field.default is dataclasses.MISSING
    )
    value = inspect.Parameter.empty if required else field.default
    factory = field.default_factory
    if factory is dataclasses.MISSING:
        factory = None
    options = default_options(value, factory)
    if node is None:
        return "" in options
    if isinstance(node, ast.Call) and normalized(
        ast.unparse(node.func)
    ) == normalized("field"):
        keywords = {item.arg: item.value for item in node.keywords}
        for key in ("alias", "init", "repr"):
            if key in keywords and expression(keywords[key]) != normalized(
                repr(getattr(field, key, None))
            ):
                return False
        if "default_factory" in keywords:
            if factory is None:
                return False
            documented_factory = expression(keywords["default_factory"])
            candidates = {
                normalized("..."),
                normalized(getattr(factory, "__name__", repr(factory))),
            }
            if source and isinstance(source.value, ast.Call):
                candidates.update(
                    expression(item.value)
                    for item in source.value.keywords
                    if item.arg == "default_factory"
                )
            return documented_factory in candidates
        if factory is not None:
            return False
        default = keywords.get("default", node.args[0] if node.args else None)
        return expression(default) in options
    if expression(node) in options:
        return True
    return source is not None and expression(node) == expression(source.value)


def schema_matches(obj: Any, documented: dict[str, ast.AnnAssign]) -> bool:
    declarations = source_fields(obj)
    if hasattr(obj, "model_fields"):
        fields = {
            name: field
            for name, field in obj.model_fields.items()
            if not name.startswith("_")
        }
    elif dataclasses.is_dataclass(obj):
        fields = {
            field.name: field
            for field in dataclasses.fields(obj)
            if not field.name.startswith("_")
        }
    elif typing.is_typeddict(obj):
        hints = typing.get_type_hints(obj, include_extras=True)
        return documented.keys() == hints.keys() and all(
            expression(node.annotation)
            in {
                annotation(hints[name]),
                expression(declarations[name].annotation)
                if name in declarations
                else "",
            }
            and node.value is None
            for name, node in documented.items()
        )
    else:
        raise TypeError("not a Pydantic model, dataclass, or TypedDict")
    # InitVar and ClassVar are source declarations, not instance/model fields.
    optional = {}
    for name, declaration in declarations.items():
        declared_type = declaration.annotation
        head = (
            declared_type.value
            if isinstance(declared_type, ast.Subscript)
            else declared_type
        )
        if expression(head) in {normalized("InitVar"), normalized("ClassVar")}:
            optional[name] = declaration
    if (
        not fields.keys() <= documented.keys()
        or documented.keys() - fields.keys() - optional.keys()
    ):
        return False
    for name, node in documented.items():
        source = declarations.get(name)
        if name in optional:
            if expression(node.annotation) != expression(
                optional[name].annotation
            ) or expression(node.value) != expression(optional[name].value):
                return False
            continue
        field = fields[name]
        types = {
            annotation(
                field.annotation if hasattr(field, "annotation") else field.type
            )
        }
        if source:
            types.add(expression(source.annotation))
        if expression(
            node.annotation
        ) not in types or not schema_default_matches(node.value, field, source):
            return False
    return True


def check_contract(kind: str, name: str, code: str) -> list[str]:
    """Compare a parsed stub with the live API contract."""
    try:
        obj = resolve(name)
        tree = ast.parse(code)
        if kind == "signature":
            if isinstance(obj, property):
                obj = obj.fget
            nodes = [
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            if not nodes or len(nodes) != len(tree.body):
                return [f"{name}: signature fence must contain function stubs"]
            overloads = (
                typing.get_overloads(obj)
                if hasattr(obj, "__module__") and hasattr(obj, "__qualname__")
                else []
            )
            shapes = [live_signature(f) for f in overloads]
            shapes.append(live_signature(obj))
            if inspect.ismethod(obj) and isinstance(obj.__self__, type):
                shapes.append(live_signature(obj.__func__))
            leaf = name.rsplit(".", 1)[-1]
            return [
                f"{name}: signature mismatch: "
                f"{'async ' if isinstance(n, ast.AsyncFunctionDef) else ''}"
                f"def {n.name}({ast.unparse(n.args)})"
                for n in nodes
                if n.name != leaf
                or not any(
                    signatures_match(signature_shape(n), shape)
                    for shape in shapes
                )
            ]
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        if len(classes) != 1 or classes[0].name != name.rsplit(".", 1)[-1]:
            return [f"{name}: schema fence must contain one class"]
        documented = {
            node.target.id: node
            for node in classes[0].body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
        }
        return (
            []
            if schema_matches(obj, documented)
            else [f"{name}: schema mismatch"]
        )
    except (
        AttributeError,
        ImportError,
        ValueError,
        TypeError,
        SyntaxError,
    ) as exc:
        return [f"{name}: {kind} cannot be verified: {exc}"]


def module_page(module: str) -> str:
    if module == "ai":
        return "ai/index"
    if module.startswith("ai.providers") or module == "ai.agents":
        return module.replace("ai_gateway", "ai-gateway").replace(
            "ai.providers.", "ai.providers/"
        )
    if module == "ai.ui.ai_sdk":
        return "ai.ui/ai-sdk/index"
    if module == "ai.models":
        return "ai/models"
    if module == "ai.ops.experimental":
        return "ops"
    return module.removeprefix("ai.")


def symbol_exists(name: str) -> bool:
    try:
        resolve(name)
        return True
    except (AttributeError, ImportError, ValueError):
        return False


def prose_symbols(text: str) -> set[str]:
    """Check qualified `ai.*` symbols referenced in prose."""
    # These are SDK-emitted OTel string keys, not Python identifiers. Other
    # string-valued keys must use quoted string literals in inline code.
    attribute_keys = {
        "ai.replay",
        "ai.hook.label",
        "ai.hook.type",
        "ai.hook.status",
    }
    return set(re.findall(r"`(ai(?:\.[A-Za-z_]\w*)+)`", text)) - attribute_keys


def check(
    root: pathlib.Path = ROOT, modules: tuple[str, ...] = MODULES
) -> list[str]:
    """Return all coverage, phantom-symbol, and tagged-contract diagnostics."""
    reference = root / REFERENCE
    pages = {
        p.relative_to(reference).with_suffix("").as_posix(): p.read_text()
        for p in reference.rglob("*.mdx")
    }
    manifest_path = root / "docs_exclusions.toml"
    manifest = (
        tomllib.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {}
    )
    exclusions = manifest.get("exclusions", {})
    errors = [
        f"{name}: exclusion needs a reason"
        for name, reason in exclusions.items()
        if not isinstance(reason, str) or not reason.strip()
    ]
    for module in modules:
        try:
            obj = resolve(module)
            exports = getattr(obj, "__all__", None)
            if exports is None:
                # No __all__: each public top-level definition is an export.
                source = ast.parse(pathlib.Path(obj.__file__).read_text())
                actual = set()
                for node in source.body:
                    if isinstance(
                        node,
                        ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
                    ):
                        actual.add(node.name)
                    elif isinstance(
                        node, ast.Assign | ast.AnnAssign | ast.TypeAlias
                    ):
                        targets = (
                            node.targets
                            if isinstance(node, ast.Assign)
                            else [node.target]
                            if isinstance(node, ast.AnnAssign)
                            else [node.name]
                        )
                        actual.update(
                            target.id
                            for target in targets
                            if isinstance(target, ast.Name)
                        )
                exports = sorted(n for n in actual if not n.startswith("_"))
            slug = module_page(module)
            slugs = (
                (
                    "ai/models",
                    "ai/params",
                    "ai/get-model",
                    "ai/experimental-generate",
                    "ai/index",
                )
                if module == "ai.models"
                else (slug,)
            )
            text = "\n".join(
                pages.get(item, pages.get(item + "/index", ""))
                for item in slugs
            )
            if not text:
                errors.append(
                    f"{module}: missing module reference page ({slug})"
                )
            for export in exports:
                name = f"{module}.{export}"
                if not symbol_exists(f"{module}.{export}"):
                    errors.append(f"{name}: exported symbol does not exist")
                elif name not in exclusions and not re.search(
                    rf"(?<!\w){re.escape(export)}(?!\w)", text
                ):
                    errors.append(f"{name}: undocumented export")
        except ImportError as exc:
            errors.append(f"{module}: import failed: {exc}")
    for slug, text in pages.items():
        for symbol in prose_symbols(text):
            if not symbol_exists(symbol):
                errors.append(f"{slug}: nonexistent documented symbol {symbol}")
        for start, header, code in fences(text):
            tag = re.fullmatch(r"python (signature|schema)=([\w.]+)", header)
            if tag:
                errors.extend(
                    f"{slug}:{start}: {error}"
                    for error in check_contract(tag[1], tag[2], code)
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    errors = check(parser.parse_args().root)
    sys.stdout.write(
        "\n".join(errors) + ("\n" if errors else "Docs API checks passed.\n")
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
