"""Copy one run's evidence into article/evidence/RUN with AWS identifiers removed.

  python3 article/share.py ct-20261210-202216-f22c

Reads runs/RUN, which is private because it holds the account ID. Stops if an account ID,
subnet, security group, VPC ID or access key ID would survive. Request files are left out. A 12-digit group after "-" is the end of a request ID, not an account.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ("manifest.json", "summary.json", "results.jsonl", "pilot_event.json",
         "cloudtrail-instance.json", "post-run-verification.txt")
NETWORK = re.compile(r"\b(subnet|sg|vpc)-[0-9a-f]{8,}\b")
LEFT = re.compile(r"(?<!-)\b\d{12}\b|\b(?:subnet|sg|vpc)-[0-9a-f]{8,}\b|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")


def share(run_id):
    src, dst = ROOT / "runs" / run_id, ROOT / "article" / "evidence" / run_id
    account = json.loads((src / "manifest.json").read_text())["account"]
    named = [src / name for name in FILES if (src / name).exists()]  # cloudtrail/verification notes are added after a run
    extra = sorted(src.glob("bill-*.json")) + sorted((src / "logs").glob("*.json")) + sorted((src / "responses").glob("*.json"))
    for path in named + extra:
        text = path.read_text().replace(account, "ACCOUNT")
        for dots in ("...", "…"):  # the run also records the account by its last four digits
            text = text.replace(dots + account[-4:], "ACCOUNT")
        text = NETWORK.sub(r"\1-REDACTED", text)
        found = LEFT.search(text)
        if found:
            sys.exit(f"STOP: {path.name} still holds an identifier at offset {found.start()}")
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print("shared", out.relative_to(ROOT))


if __name__ == "__main__":
    share(sys.argv[1])
