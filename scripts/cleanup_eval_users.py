"""Delete synthetic eval-*@eval.twiggy.local users from Supabase Auth and verify cascade.

Usage:
    uv run python scripts/cleanup_eval_users.py --dry-run
    uv run python scripts/cleanup_eval_users.py
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import UUID

import httpx
import psycopg

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.auth.supabase import SupabaseAuthClient  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.services.profiles import EVAL_EMAIL_DOMAIN  # noqa: E402


def _is_eval_email(email: str | None) -> bool:
    if not email:
        return False
    lowered = email.strip().lower()
    return lowered.startswith("eval-") and lowered.endswith(f"@{EVAL_EMAIL_DOMAIN}")


async def _find_eval_users(client: SupabaseAuthClient) -> list[tuple[UUID, str]]:
    matched: list[tuple[UUID, str]] = []
    page = 1
    per_page = 100
    while True:
        users = await client.admin_list_users(page=page, per_page=per_page)
        if not users:
            break
        for user in users:
            email = user.get("email")
            if _is_eval_email(email):
                matched.append((UUID(user["id"]), email))
        if len(users) < per_page:
            break
        page += 1
    return matched


async def cleanup(dry_run: bool) -> None:
    settings = get_settings()
    async with httpx.AsyncClient(timeout=15.0) as http_client:
        auth_client = SupabaseAuthClient(
            http_client=http_client,
            supabase_url=settings.supabase_url,
            publishable_key=settings.supabase_publishable_key,
            secret_key=settings.supabase_secret_key.get_secret_value(),
        )
        matched = await _find_eval_users(auth_client)
        print(f"Found {len(matched)} eval user(s) matching eval-*@{EVAL_EMAIL_DOMAIN}.")
        if not matched:
            return

        if dry_run:
            for uid, email in matched:
                print(f"  [dry-run] would delete {uid} ({email})")
            return

        deleted_ids: list[UUID] = []
        for uid, email in matched:
            await auth_client.admin_delete_user(uid)
            deleted_ids.append(uid)
            print(f"  deleted {uid} ({email})")

    with psycopg.connect(settings.database_url.get_secret_value(), connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM public.user_profiles WHERE id = ANY(%s)",
                (deleted_ids,),
            )
            remaining_profiles = cur.fetchone()[0]
            cur.execute(
                "SELECT count(*) FROM public.user_allergens WHERE user_id = ANY(%s)",
                (deleted_ids,),
            )
            remaining_allergens = cur.fetchone()[0]

    print(
        f"Cascade check: remaining user_profiles={remaining_profiles}, "
        f"remaining user_allergens={remaining_allergens}."
    )
    if remaining_profiles != 0 or remaining_allergens != 0:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Delete synthetic eval-*@{EVAL_EMAIL_DOMAIN} users from Supabase."
    )
    parser.add_argument("--dry-run", action="store_true", help="List matches without deleting.")
    args = parser.parse_args()
    asyncio.run(cleanup(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
