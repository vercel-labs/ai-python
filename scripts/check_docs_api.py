"""Check public export coverage and tagged API contracts."""

from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import inspect
import pathlib
import re
import sys
import tomllib
import typing
from typing import Any

ParameterShape = tuple[str, str, str, str]
SignatureShape = tuple[tuple[ParameterShape, ...], str]
LiveParameterShape = tuple[str, str, str, set[str]]
LiveSignatureShape = tuple[tuple[LiveParameterShape, ...], str]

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
    "ai.telemetry",
    "ai.testing",
    "ai.tools",
    "ai.types",
    "ai.ui.ai_sdk",
    "ai.util",
)
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```\s*$", re.M | re.S)


def resolve(name: str) -> Any:
    """Resolve the longest importable module, then its public attributes."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:end]))
        except ModuleNotFoundError as exc:
            requested = ".".join(parts[:end])
            if exc.name != requested and not requested.startswith(
                f"{exc.name}."
            ):
                raise
            continue
        for part in parts[end:]:
            obj = getattr(obj, part)
        return obj
    raise ValueError(f"no module in {name}")


def normalized(value: str) -> str:
    """Ignore formatting and spelling of typing/builtins qualification only."""
    value = value.replace("typing.", "").replace("builtins.", "")
    value = re.sub(
        r"\b(?:dataclasses\.field|pydantic\.Field|Field)\(", "field(", value
    )
    try:
        node = ast.parse(value, mode="eval").body
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return normalized(node.value)
        return ast.dump(node, include_attributes=False)
    except SyntaxError:
        return value


def annotation(value: object) -> str:
    if value is inspect.Signature.empty:
        return ""
    if isinstance(value, str):
        return normalized(value)
    return normalized(inspect.formatannotation(value))


def expression(node: ast.expr | None) -> str:
    return normalized(ast.unparse(node)) if node is not None else ""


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
    return tuple(result), expression(node.returns)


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
    return tuple(
        (
            p.name,
            p.kind.name,
            annotation(p.annotation),
            default_options(p.default, factories.get(p.name)),
        )
        for p in sig.parameters.values()
    ), annotation(sig.return_annotation)


def signatures_match(
    documented: SignatureShape,
    runtime: LiveSignatureShape,
) -> bool:
    params, returns = documented
    live_params, live_returns = runtime
    return (
        returns == live_returns
        and len(params) == len(live_params)
        and all(
            doc[:3] == live[:3] and doc[3] in live[3]
            for doc, live in zip(params, live_params, strict=True)
        )
    )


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
            shapes = [live_signature(f) for f in typing.get_overloads(obj)]
            shapes.append(live_signature(obj))
            return [
                f"{name}: signature mismatch: {ast.unparse(n.args)}"
                for n in nodes
                if not any(
                    signatures_match(signature_shape(n), shape)
                    for shape in shapes
                )
            ]
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        if len(classes) != 1:
            return [f"{name}: schema fence must contain one class"]
        documented = {
            n.target.id: (expression(n.annotation), expression(n.value))
            for n in classes[0].body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
        }
        if hasattr(obj, "model_fields"):
            fields = {
                key: (
                    annotation(field.annotation),
                    default_options(
                        inspect.Parameter.empty
                        if field.is_required()
                        else field.default,
                        field.default_factory,
                    ),
                )
                for key, field in obj.model_fields.items()
                if not key.startswith("_")
            }
        elif dataclasses.is_dataclass(obj):
            fields = {
                field.name: (
                    annotation(field.type),
                    default_options(
                        field.default,
                        None
                        if field.default_factory is dataclasses.MISSING
                        else field.default_factory,
                    ),
                )
                for field in dataclasses.fields(obj)
                if not field.name.startswith("_")
            }
        elif typing.is_typeddict(obj):
            fields = {
                key: (annotation(value), {""})
                for key, value in typing.get_type_hints(
                    obj, include_extras=True
                ).items()
            }
        else:
            return [f"{name}: not a Pydantic model, dataclass, or TypedDict"]
        matches = documented.keys() == fields.keys() and all(
            documented[key][0] == value[0] and documented[key][1] in value[1]
            for key, value in fields.items()
        )
        return (
            []
            if matches
            else [
                f"{name}: schema mismatch; documented={documented!r}; "
                f"runtime={fields!r}"
            ]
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
                exports = manifest.get("exports", {}).get(module)
                if exports is None:
                    errors.append(
                        f"{module}: missing __all__ or checked export manifest"
                    )
                    continue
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
                actual = {name for name in actual if not name.startswith("_")}
                if set(exports) != actual:
                    errors.append(
                        f"{module}: export manifest drift: "
                        f"{sorted(actual.symmetric_difference(exports))}"
                    )
            slug = module_page(module)
            text = pages.get(slug, pages.get(slug + "/index", ""))
            if not text:
                errors.append(
                    f"{module}: missing module reference page ({slug})"
                )
            for export in exports:
                name = f"{module}.{export}"
                if not hasattr(obj, export):
                    errors.append(f"{name}: exported symbol does not exist")
                elif name not in exclusions and not re.search(
                    rf"(?<![\w.]){re.escape(export)}(?!\w)", text
                ):
                    errors.append(f"{name}: undocumented export")
        except ImportError as exc:
            errors.append(f"{module}: import failed: {exc}")
    for slug, text in pages.items():
        for symbol in re.findall(r"`(ai(?:\.[A-Za-z_]\w*)+)`", text):
            try:
                resolve(symbol)
            except (AttributeError, ImportError, ValueError):
                errors.append(f"{slug}: nonexistent documented symbol {symbol}")
        # Bare inline names on a module page are also declarations. Resolve
        # names in API lists/headings, not arbitrary prose parameter names.
        namespace = next(
            (
                m
                for m in modules
                if module_page(m) in (slug, slug.removesuffix("/index"))
            ),
            None,
        )
        if namespace == "ai.util":
            for match in re.finditer(r"^\s*- `([A-Za-z_]\w*)`\s*$", text, re.M):
                try:
                    resolve(f"{namespace}.{match[1]}")
                except (AttributeError, ImportError, ValueError):
                    errors.append(
                        f"{slug}: nonexistent documented symbol "
                        f"{namespace}.{match[1]}"
                    )
        for match in FENCE.finditer(text):
            tag = re.fullmatch(
                r"python (signature|schema)=([\w.]+)", match[1].strip()
            )
            if tag:
                errors.extend(
                    f"{slug}:{text.count(chr(10), 0, match.start()) + 1}: "
                    f"{error}"
                    for error in check_contract(tag[1], tag[2], match[2])
                )
            elif (
                match[1]
                .strip()
                .startswith(("python signature", "python schema"))
            ):
                errors.append(f"{slug}: malformed API fence {match[1]!r}")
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
