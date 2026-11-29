"""Check a clean, source-only release tree and print finding locations only."""
from pathlib import Path
import hashlib
import os
import re
import stat
import sys

ROOT = Path(__file__).resolve().parent
TEXT_EXTENSIONS = {".py", ".md", ".json", ".csv", ".txt", ".yml"}
APPROVED_DEMO_ASSETS = {
    "docs/demo/community-overview.jpg": "6d86ce2ecb813e5fcca14a6822fbf75c2bdae9da33c346aa2d15f969d9d7ce58",
    "docs/demo/sd15-paper-boat.png": "0ced3081dcfcf242f51663fc28036d2ea1e2227b539ec557f033e9c44f09adb8",
}
PRIVATE_PARTS = {
    ".git", ".venv", "__pycache__", "cache", "data", "node_modules", "logs",
    "output", "results", "reports", "sessions", "exports",
}
PATTERNS = {
    "machine path": r"(?im)(?:\b[a-z]:[\\/](?:users[\\/]|ia-local(?:[\\/]|$))|/(?:home|Users)/[\w.-]+)",
    "credential": r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-(?:proj-)?)[A-Za-z0-9_]{16,}|hf_[A-Za-z0-9]{20,}\b|AKIA[A-Z0-9]{16}\b|(?i:password|secret|api[_-]?key|access[_-]?token)[\"']?\s*[:=]\s*[\"'][^\"'\n]{12,}[\"']",
    "personal email": r"(?i)\b[\w.+-]+@[a-z0-9.-]+\.(?:com|net|org|io|br)\b",
    "excluded content": r"(?i)\b(?:n[s]fw|uncen[s]ored|a[b]literat\w*|po[r]n\w*|ero[t]ic\w*|nudi[t]y|dolp[h]in3|civi[t]ai)\b",
}


def walk_public_tree(root):
    for directory, names, files in os.walk(root, followlinks=False):
        for name in sorted(names):
            path = Path(directory) / name
            attrs = getattr(path.lstat(), "st_file_attributes", 0)
            if path.is_symlink() or attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT or name.lower() in PRIVATE_PARTS:
                names.remove(name)
                yield path
        for name in sorted(files):
            yield Path(directory) / name


def audit(root=ROOT):
    findings = []
    count = 0
    for path in walk_public_tree(root):
        relative = path.relative_to(root)
        rel = relative.as_posix()
        file_attributes = getattr(path.lstat(), "st_file_attributes", 0)
        if path.is_symlink() or file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            findings.append((rel, 0, "link or junction"))
            continue
        if any(p.lower() in PRIVATE_PARTS for p in relative.parts):
            findings.append((rel, 0, "private or generated path"))
            continue
        if path.is_dir():
            continue
        count += 1
        if rel in APPROVED_DEMO_ASSETS:
            with path.open("rb") as asset:
                digest = hashlib.file_digest(asset, "sha256").hexdigest()
            if digest != APPROVED_DEMO_ASSETS[rel]:
                findings.append((rel, 0, "demo digest differs from reviewed asset"))
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS and rel not in {".gitignore", "LICENSE"}:
            findings.append((rel, 0, "extension outside source allowlist"))
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeError:
            findings.append((rel, 0, "non-UTF-8 content"))
            continue
        if len(raw) > 2 * 1024**2 or b"\0" in raw:
            findings.append((rel, 0, "large/binary content"))
        for name, pattern in PATTERNS.items():
            if name == "credential" and rel == "audit_release.py":
                continue
            for match in re.finditer(pattern, rel + "\n" + text):
                findings.append((rel, (rel + "\n" + text).count("\n", 0, match.start()), name))
    return count, findings


if __name__ == "__main__":
    count, findings = audit()
    for path, line, kind in findings:
        print(f"{path}:{line} [{kind}]")
    print(f"{count} publication files inspected; {len(findings)} findings.")
    sys.exit(bool(findings))
