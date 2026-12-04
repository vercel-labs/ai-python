"""Check reference style and run tagged offline examples."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = pathlib.Path("docs/ai-python/content/docs/reference")
LABELS = (
    "# Fragment (not standalone)",
    "# Illustrative (requires credentials)",
    "# Illustrative (requires external CLI)",
)
# The audit hook blocks Python socket networking, including imported SDKs.
# This is a deterministic-test guard, not a sandbox for hostile code.
BOOTSTRAP = """
import sys

def offline(event, args):
    if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo',
                 'socket.bind', 'subprocess.Popen', 'os.system',
                 'os.posix_spawn'}:
        raise RuntimeError('docs snippets cannot use network or subprocesses')
sys.addaudithook(offline)
exec(compile(sys.argv[1], sys.argv[2], 'exec'), {'__name__': '__main__'})
"""


def check_text(
    text: str, path: pathlib.Path, *, timeout: float = 30
) -> list[str]:
    """Check one page; execute each test fence in a fresh Python process."""
    errors = [
        f"{path}:{number}: em dash"
        for number, line in enumerate(text.splitlines(), 1)
        if "—" in line
    ]
    fence = None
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
                tag = fence[1]
                source = "\n".join(code) + "\n"
                location = f"{path}:{start}"
                if tag == "python test":
                    # Keep interpreter discovery only; do not pass API keys,
                    # cloud credentials, HOME, or provider configuration.
                    env = {
                        key: value
                        for key, value in os.environ.items()
                        if key in {"PATH", "SYSTEMROOT", "WINDIR"}
                    }
                    try:
                        result = subprocess.run(
                            [
                                sys.executable,
                                "-I",
                                "-c",
                                BOOTSTRAP,
                                source,
                                location,
                            ],
                            capture_output=True,
                            text=True,
                            timeout=timeout,
                            env=env,
                            check=False,
                        )
                        if result.returncode:
                            errors.append(
                                f"{location}: snippet exited "
                                f"{result.returncode}: {result.stderr.strip()}"
                            )
                    except subprocess.TimeoutExpired:
                        errors.append(
                            f"{location}: snippet exceeded {timeout}s"
                        )
                elif tag == "python":
                    if not code or code[0] not in LABELS:
                        errors.append(
                            f"{location}: untagged python fence needs an "
                            "explicit fragment/illustrative label"
                        )
                elif tag.startswith("python") and not re.fullmatch(
                    r"python (signature|schema)=[\w.]+", tag
                ):
                    errors.append(
                        f"{location}: unsupported Python fence tag {tag!r}"
                    )
                fence = None
                code = []
            else:
                code.append(line)
            continue
        if marker:
            fence = (marker[1], marker[2].strip())
            start = line_no
            continue
        if re.search(r"</?[A-Z][A-Za-z0-9_.]*(?=\s|/?>|$)", line):
            errors.append(f"{path}:{line_no}: raw capitalized JSX tag")
        if re.match(r"^#\s", line):
            errors.append(
                f"{path}:{line_no}: body H1 duplicates frontmatter title"
            )
    if fence:
        errors.append(f"{path}:{start}: unclosed code fence")
    return errors


def check_frontmatter(text: str, path: pathlib.Path) -> list[str]:
    """Check required top-level YAML string scalars in page frontmatter.

    Required fields support plain, quoted, and indented block scalars. Other
    YAML forms are rejected for these fields rather than guessed.
    """
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        return [f"{path}:1: missing YAML frontmatter"]
    try:
        end = lines.index("---", 1)
    except ValueError:
        return [f"{path}:1: unclosed YAML frontmatter"]

    required = {"title", "description", "type", "summary"}
    values: dict[str, str] = {}
    errors = []
    for index, line in enumerate(lines[1:end], 1):
        match = re.match(
            r"^(title|description|type|summary):(?:\s|$)(.*)$", line
        )
        if not match:
            continue
        key, raw = match.groups()
        if key in values:
            errors.append(f"{path}:{index + 1}: duplicate frontmatter {key}")
            continue
        raw = raw.strip()
        value = ""
        if re.fullmatch(r"[|>][+-]?(?:\s+#.*)?", raw):
            block = []
            for continuation in lines[index + 1 : end]:
                if continuation and not continuation[0].isspace():
                    break
                block.append(continuation.strip())
            value = " ".join(block).strip()
        elif raw.startswith('"'):
            try:
                parsed, offset = json.JSONDecoder().raw_decode(raw)
                tail = raw[offset:].strip()
                if isinstance(parsed, str) and (
                    not tail or tail.startswith("#")
                ):
                    value = parsed
            except ValueError:
                pass
        elif raw.startswith("'"):
            quoted = re.fullmatch(r"'((?:[^']|'')*)'\s*(?:#.*)?", raw)
            if quoted:
                value = quoted[1].replace("''", "'")
        else:
            value = re.split(r"\s+#", raw, maxsplit=1)[0].strip()
            if (
                re.match(r"^[\[\]{}&*!|>'\"%@`#]", value)
                or re.search(r":(?:\s|$)", value)
                or value.lower() in {"null", "~", "true", "false"}
                or re.fullmatch(
                    r"[-+]?(?:\d[\d_.]*|\.\d[\d_]*)(?:[eE][-+]?\d+)?", value
                )
            ):
                value = ""
        values[key] = value.strip()

    for key in sorted(required):
        if not values.get(key):
            errors.append(
                f"{path}:1: frontmatter {key} must be a non-empty string"
            )
    if values.get("type") and values["type"] != "reference":
        errors.append(f"{path}:1: frontmatter type must be reference")
    return errors


def check(root: pathlib.Path = ROOT) -> list[str]:
    pages = sorted((root / REFERENCE).rglob("*.mdx"))
    if not pages:
        return [f"{root / REFERENCE}: no reference pages found"]
    errors = []
    for page in pages:
        text = page.read_text()
        errors.extend(check_frontmatter(text, page))
        errors.extend(check_text(text, page))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    errors = check(parser.parse_args().root)
    sys.stdout.write(
        "\n".join(errors)
        + ("\n" if errors else "Docs snippet checks passed.\n")
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
