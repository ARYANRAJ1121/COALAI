"""Create the local Prometheus bearer-token file used by Docker Compose."""

from __future__ import annotations

import secrets
from pathlib import Path


def main() -> None:
    secret_dir = Path(".secrets")
    secret_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    token_path = secret_dir / "metrics_token"
    try:
        with token_path.open("x", encoding="utf-8") as token_file:
            token_file.write(secrets.token_hex(32))
    except FileExistsError:
        print(f"Metrics token already exists at {token_path}; left it unchanged.")
        return
    try:
        token_path.chmod(0o600)
    except OSError:
        # Windows ACLs control file access; chmod is best-effort there.
        pass
    print(f"Created the ignored local metrics token at {token_path}.")


if __name__ == "__main__":
    main()
