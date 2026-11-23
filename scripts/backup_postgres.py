"""Create a plain-SQL backup from the local Compose PostgreSQL service."""

from __future__ import annotations

import argparse
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="coalai", help="Database name (default: coalai)")
    parser.add_argument("--user", default="coalai", help="Database user (default: coalai)")
    parser.add_argument("--output-dir", type=Path, default=Path("backups"))
    parser.add_argument("--container", help="Use a named PostgreSQL container instead of Compose")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = args.output_dir / f"coalai-{stamp}.sql"
    command = (
        ["docker", "exec", args.container]
        if args.container
        else ["docker", "compose", "exec", "-T", "postgres"]
    )
    result = subprocess.run(
        command + [
            "pg_dump", "--format=plain", "--no-owner", "--no-acl",
            "-U", args.user, "-d", args.database,
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode:
        raise SystemExit(result.stderr.decode(errors="replace"))
    if not result.stdout:
        raise SystemExit("pg_dump returned an empty backup; no file was written.")

    with destination.open("xb") as backup:
        backup.write(result.stdout)
    try:
        destination.chmod(0o600)
    except OSError:
        pass
    print(f"Database backup written: {destination} ({len(result.stdout)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
