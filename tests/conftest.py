"""Test settings: fixed credentials and a database URL that is never connected to.

These run before any project module is imported, and override values from .env
(python-dotenv does not replace variables that are already set).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.update(
    DATABASE_URL="postgresql+asyncpg://unused:unused@127.0.0.1:9/unused",
    ADMIN_USERNAME="test-teacher",
    ADMIN_PASSWORD="test-password-123",
    SESSION_SECRET="s" * 48,
    COOKIE_SECURE="false",
    APP_ENV="test",
)
