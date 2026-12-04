"""Check reference/basic navigation entries and internal documentation links."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTENT = pathlib.Path("docs/ai-python/content/docs")


def check(root: pathlib.Path = ROOT) -> list[str]:
    """Check slugs and explicit reference/basic navigation."""
    content = root / CONTENT
    pages = sorted(content.rglob("*.mdx"))
    if not pages:
        return [f"{content}: no docs pages found"]
    slugs = set()
    for page in pages:
        slug = page.relative_to(content).with_suffix("").as_posix()
        if slug == "index":
            slug = ""
        elif slug.endswith("/index"):
            slug = slug.removesuffix("/index")
        slugs.add("/docs" + ("/" + slug if slug else ""))
    errors = []
    for page in pages:
        relative = page.relative_to(content)
        if relative.parts[0] not in {"reference", "basics"}:
            continue
        # An index belongs to its directory's parent navigation entry.
        target = page.parent if page.stem == "index" else page
        while target != content:
            meta = target.parent / "meta.json"
            try:
                entries = json.loads(meta.read_text()).get("pages", [])
                if not isinstance(entries, list):
                    raise ValueError("pages must be a list")
                # Fumadocs supports !hidden, ...rest, and [label](slug).
                # Hidden pages are explicit entries; ...rest is not explicit.
                names = {
                    re.sub(r"^\[[^]]*\]\(([^)]+)\)$", r"\1", item).lstrip("!")
                    for item in entries
                    if isinstance(item, str)
                }
                name = target.stem if target.suffix == ".mdx" else target.name
                if name not in names:
                    errors.append(
                        f"{page}: {name!r} is not registered in {meta}"
                    )
            except (OSError, ValueError) as exc:
                errors.append(f"{page}: invalid or missing {meta}: {exc}")
            target = target.parent
        # Match Markdown, MDX attributes, autolinks, and bare internal URLs.
        # Fenced examples can also contain links, which must remain valid.
        for match in re.finditer(
            r"(?<![\w/.:])/docs(?:/[^\s<>\"'`\])}]*)?", page.read_text()
        ):
            url = match[0].rstrip(".,;:")
            path = urllib.parse.unquote(urllib.parse.urlsplit(url).path).rstrip(
                "/"
            )
            path = re.sub(r"\.mdx?$", "", path)
            if path not in slugs:
                errors.append(f"{page}: broken internal link {url}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    errors = check(parser.parse_args().root)
    sys.stdout.write(
        "\n".join(errors) + ("\n" if errors else "Docs link checks passed.\n")
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
