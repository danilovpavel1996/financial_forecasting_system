"""Stop the MetaApi cloud terminal — the one-job, always-safe escape hatch.

The terminal bills by the hour while deployed, so anything that can leave it
running needs a way to shut it down that cannot itself hang. Used by the
dashboard when its refresh subprocess is killed on timeout (a killed process
never reaches its own undeploy), and by hand when a terminal is found stuck
in DEPLOYED.

Deliberately plain REST, not the SDK: no deploy, no broker login, no
subscription — just the one call, which takes effect immediately precisely
because nothing is connected.

Usage:
    .venv/bin/python scripts/undeploy_terminal.py
"""
from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request

PROVISIONING = ("https://mt-provisioning-api-v1.agiliumtrade.agiliumtrade.ai"
                "/users/current/accounts")


def undeploy() -> int:
    from dotenv import load_dotenv
    load_dotenv()
    token      = os.environ.get("METAAPI_TOKEN")
    account_id = os.environ.get("METAAPI_ACCOUNT_ID")
    if not token or not account_id:
        print("METAAPI_TOKEN / METAAPI_ACCOUNT_ID missing.", file=sys.stderr)
        return 1
    req = urllib.request.Request(f"{PROVISIONING}/{account_id}/undeploy",
                                 method="POST",
                                 headers={"auth-token": token})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            print(f"  Undeploy accepted (HTTP {r.status}).")
            return 0
    except urllib.error.HTTPError as exc:
        print(f"  Undeploy rejected (HTTP {exc.code}): {exc.reason}",
              file=sys.stderr)
    except Exception as exc:
        print(f"  Undeploy failed: {exc}", file=sys.stderr)
    print("  The terminal may still be deployed and billing — check "
          "app.metaapi.cloud.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(undeploy())
