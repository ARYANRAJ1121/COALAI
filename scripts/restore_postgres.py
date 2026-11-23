"""Restore a plain-SQL backup into an empty local Compose database."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup_file", type=Path)
    parser.add_argument("--database", required=True, help="Target database; use an empty isolated DB")
    parser.add_argument("--user", default="coalai", help="Database user (default: coalai)")
    parser.add_argument("--container", help="Use a named PostgreSQL container instead of Compose")
    args = parser.parse_args()

    if not args.backup_file.is_file():
        raise SystemExit(f"Backup file does not exist: {args.backup_file}")
    sql_dump = args.backup_file.read_bytes()
    if not sql_dump:
        raise SystemExit("Backup file is empty.")
    command = (
        ["docker", "exec", "-i", args.container]
        if args.container
        else ["docker", "compose", "exec", "-T", "postgres"]
    )
    result = subprocess.run(
        command + [
            "psql", "--set=ON_ERROR_STOP=1", "--single-transaction",
            "-U", args.user, "-d", args.database,
        ],
        input=sql_dump,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    print(f"Backup restored into database '{args.database}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
