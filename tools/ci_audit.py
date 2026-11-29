"""Run the publication scanner on a tracked-files-only CI snapshot."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_release import audit


def main():
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    with tempfile.TemporaryDirectory() as temporary:
        public = Path(temporary)
        for file in output.decode("utf-8").split("\0"):
            if not file:
                continue
            source = ROOT / file
            target = public / file
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Only regular tracked source files are permitted: {file}")
            shutil.copyfile(source, target)
        count, findings = audit(public)
        for path, line, kind in findings:
            print(f"{path}:{line} [{kind}]")
        print(f"Scanned {count} tracked files; {len(findings)} findings.")
        return bool(findings)


if __name__ == "__main__":
    raise SystemExit(main())
