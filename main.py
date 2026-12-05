"""Start the local API on 127.0.0.1 unless LCLA_HOST overrides it."""

from __future__ import annotations

import logging

import uvicorn

from app.core.config import load_config


def main() -> None:
    config = load_config()
    if config.system.host not in {"127.0.0.1", "localhost", "::1"}:
        logging.warning("Host %s is not loopback. This service has no network authentication.", config.system.host)
    uvicorn.run(
        "app.api.server:app",
        host=config.system.host,
        port=config.system.port,
        reload=False,
        factory=False,
    )


if __name__ == "__main__":
    main()
