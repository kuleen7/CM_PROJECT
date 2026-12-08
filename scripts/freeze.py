"""Record what was frozen before the test set was scored: hashes of PREREG.md, the code, and the test set."""
import hashlib, json, subprocess, sys, datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clinicmix.config import REPO, MIXES


def sha(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.read_bytes())
    return h.hexdigest()


def main():
    code = list((REPO / "clinicmix").glob("*.py"))
    out = {"frozen_at_local": datetime.datetime.now().isoformat(timespec="seconds"),
           "prereg_sha256": sha([REPO / "PREREG.md"]), "code_sha256": sha(code),
           "test_fingerprint": json.loads((REPO / "results" / "test_v1_fingerprint.json").read_text()),
           "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip(),
           "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=REPO).stdout.strip())}
    (REPO / "results" / "test_v1_freeze.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
