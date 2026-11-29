"""Inventory declared licensing metadata for every pinned PyPI dependency."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def package_metadata(item):
    (name, version), modules = item
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    with urlopen(url, timeout=20) as response:
        metadata = json.load(response)["info"]
    expression = metadata.get("license_expression")
    classifiers = [value for value in metadata.get("classifiers", []) if value.startswith("License ::")]
    raw = metadata.get("license") or ""
    short_license = raw.strip() if len(raw) <= 120 and "\n" not in raw else None
    return {
        "name": name, "version": version, "modules": sorted(modules),
        "license_expression": expression, "license_classifiers": classifiers,
        "short_license_field": short_license, "requires_python": metadata.get("requires_python"),
        "source": f"https://pypi.org/project/{name}/{version}/",
        "review_required": not (expression or classifiers or short_license),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    selected = {}
    for lock in sorted((ROOT / "locks").glob("*.txt")):
        for match in re.finditer(r"(?m)^([a-zA-Z0-9_.-]+)==([a-zA-Z0-9_.+!-]+)", lock.read_text(encoding="utf-8")):
            selected.setdefault(match.groups(), set()).add(lock.stem)
    if not selected:
        raise RuntimeError("No pinned dependency entries found.")
    with ThreadPoolExecutor(max_workers=8) as pool:
        matrix = list(pool.map(package_metadata, sorted(selected.items())))
    report = json.dumps({"basis": "PyPI declarations; native components and notices require separate review",
                         "packages": matrix}, ensure_ascii=False, indent=2) + "\n"
    if options.output:
        with options.output.open("x", encoding="utf-8") as out:
            out.write(report)
    else:
        print(report, end="")
    print(f"Reviewed metadata for {len(matrix)} package-version pairs", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
