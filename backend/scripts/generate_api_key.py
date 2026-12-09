"""Generate a new API key for a principal and team.

Usage (from the project root):
    python -m scripts.generate_api_key --principal alice --team hr [--expires-in-days 90]

The plaintext key is printed ONCE to your terminal. Give it to its owner through a secure
channel and do not save it in files, tickets or chat. Only the JSON record (which holds the
hash, never the key) belongs in configuration.
"""

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta

from src.security.api_keys import ApiKeyConfigurationError, generate_api_key
from src.security.policy import DOCUMENTED_TENANT_ID, InvalidTenantError, Team


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate an API key (printed once).")
    parser.add_argument("--principal", required=True, help="Stable identity, e.g. 'alice'")
    parser.add_argument("--team", required=True, choices=[team.value for team in Team])
    parser.add_argument(
        "--tenant",
        default=DOCUMENTED_TENANT_ID,
        help=f"Tenant slug (default: {DOCUMENTED_TENANT_ID}; must match ingested documents)",
    )
    parser.add_argument("--expires-in-days", type=int, default=None)
    args = parser.parse_args(argv)

    expires_at = None
    if args.expires_in_days is not None:
        if args.expires_in_days < 1:
            print("--expires-in-days must be at least 1", file=sys.stderr)
            return 1
        expires_at = datetime.now(UTC) + timedelta(days=args.expires_in_days)

    try:
        generated = generate_api_key(
            principal_id=args.principal,
            team=Team(args.team),
            expires_at=expires_at,
            tenant_id=args.tenant,
        )
    except (ApiKeyConfigurationError, InvalidTenantError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    record = generated.record
    entry = {
        "key_id": record.key_id,
        "principal_id": record.principal_id,
        "team": record.team.value,
        "tenant_id": record.tenant_id,
        "key_hash": record.key_hash,
        "expires_at": record.expires_at.isoformat() if record.expires_at else None,
    }
    print("API key (shown once, store it securely):")
    print(f"  {generated.plaintext}")
    print("\nAdd this record to the API_KEY_RECORDS JSON array (it contains no secret):")
    print(json.dumps(entry))
    return 0


if __name__ == "__main__":
    sys.exit(main())
