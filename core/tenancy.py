from fastapi import Header

from core.config import get_settings


async def get_current_org_id(
    x_org_id: str | None = Header(default=None, alias="X-Org-Id"),
) -> str:
    """Temporary tenancy dependency until the auth module supplies JWT org context."""
    cleaned = (x_org_id or "").strip()
    if cleaned:
        return cleaned
    return get_settings().default_org_id
