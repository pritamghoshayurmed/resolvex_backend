from typing import Any

import boto3
from botocore.config import Config

from core.config import Settings, get_settings


def create_boto3_client(
    service_name: str,
    settings: Settings | None = None,
    *,
    connect_timeout: int = 10,
    read_timeout: int = 60,
) -> Any:
    """Create a configured boto3 client using Settings or the default AWS credential chain."""
    cfg = settings or get_settings()
    kwargs: dict[str, Any] = {
        "region_name": cfg.aws_region,
        "config": Config(
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    }
    if cfg.aws_access_key_id and cfg.aws_secret_access_key:
        kwargs["aws_access_key_id"] = cfg.aws_access_key_id
        kwargs["aws_secret_access_key"] = cfg.aws_secret_access_key
        if cfg.aws_session_token:
            kwargs["aws_session_token"] = cfg.aws_session_token

    return boto3.client(service_name, **kwargs)
