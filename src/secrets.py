"""Pluggable secret management providers (env, mounted secret file, HashiCorp Vault, AWS Secrets Manager)."""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from typing import Optional, Protocol

from pydantic import SecretStr

from src.exceptions import ConfigurationError

logger = logging.getLogger("anits_automation.secrets")

SUPPORTED_SECRET_BACKENDS: frozenset[str] = frozenset({"env", "file", "vault", "aws"})


class SecretProvider(Protocol):
    """Interface for resolving sensitive API credentials without exposing raw values."""

    backend_name: str

    def get_api_key(self) -> tuple[SecretStr, str]:
        """Resolve the Gemini API key as a Pydantic SecretStr and source label."""
        ...


class EnvSecretProvider:
    """Resolve GOOGLE_API_KEY (primary) or GEMINI_API_KEY (fallback) from environment."""

    backend_name = "env"

    def get_api_key(self) -> tuple[SecretStr, str]:
        google_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if google_key:
            return SecretStr(google_key), "env:GOOGLE_API_KEY"

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            return SecretStr(gemini_key), "env:GEMINI_API_KEY"

        raise ConfigurationError(
            "Missing Gemini API credentials. Set GOOGLE_API_KEY (primary) or "
            "GEMINI_API_KEY (fallback) in your environment or .env file, configure a "
            "secret backend (SECRET_BACKEND=file|vault|aws), or run with --mock.",
            context={"backend": self.backend_name},
        )


class FileSecretProvider:
    """Resolve API key from a mounted secret file (e.g., Docker/Kubernetes secret mount)."""

    backend_name = "file"

    def __init__(self, file_path: Optional[Path] = None) -> None:
        raw_path = str(file_path) if file_path else os.getenv("GOOGLE_API_KEY_FILE", "").strip()
        self.file_path = Path(raw_path) if raw_path else None

    def get_api_key(self) -> tuple[SecretStr, str]:
        if self.file_path is None:
            raise ConfigurationError(
                "SECRET_BACKEND=file requires GOOGLE_API_KEY_FILE to point to a readable secret file.",
                context={"backend": self.backend_name},
            )
        if not self.file_path.exists() or not self.file_path.is_file():
            raise ConfigurationError(
                f"Configured secret file '{self.file_path}' does not exist or is not a file.",
                context={"backend": self.backend_name, "path": str(self.file_path)},
            )
        value = self.file_path.read_text(encoding="utf-8").strip()
        if not value:
            raise ConfigurationError(
                f"Configured secret file '{self.file_path}' is empty.",
                context={"backend": self.backend_name, "path": str(self.file_path)},
            )
        return SecretStr(value), f"file:{self.file_path.name}"


class VaultSecretProvider:
    """Resolve API key from HashiCorp Vault KV v2 using `hvac` (optional dependency)."""

    backend_name = "vault"

    def get_api_key(self) -> tuple[SecretStr, str]:
        vault_addr = os.getenv("VAULT_ADDR", "").strip()
        vault_token = os.getenv("VAULT_TOKEN", "").strip()
        vault_path = os.getenv("VAULT_SECRET_PATH", "").strip()
        vault_mount = os.getenv("VAULT_MOUNT_POINT", "secret").strip() or "secret"
        secret_field = os.getenv("VAULT_SECRET_FIELD", "GOOGLE_API_KEY").strip() or "GOOGLE_API_KEY"

        if not vault_addr or not vault_token or not vault_path:
            raise ConfigurationError(
                "SECRET_BACKEND=vault requires VAULT_ADDR, VAULT_TOKEN, and VAULT_SECRET_PATH.",
                context={"backend": self.backend_name},
            )

        try:
            hvac = importlib.import_module("hvac")
        except ImportError as exc:
            raise ConfigurationError(
                "SECRET_BACKEND=vault requires the optional 'hvac' package (`pip install hvac`).",
                context={"backend": self.backend_name},
            ) from exc

        try:
            client = hvac.Client(url=vault_addr, token=vault_token)
            response = client.secrets.kv.v2.read_secret_version(
                path=vault_path,
                mount_point=vault_mount,
            )
            data = response.get("data", {}).get("data", {})
            value = str(data.get(secret_field) or data.get("GEMINI_API_KEY") or "").strip()
        except Exception as exc:
            raise ConfigurationError(
                f"Failed to read Gemini credential from HashiCorp Vault: {type(exc).__name__}",
                context={"backend": self.backend_name, "vault_path": vault_path},
            ) from exc

        if not value:
            raise ConfigurationError(
                f"Vault secret at '{vault_path}' did not contain '{secret_field}'.",
                context={"backend": self.backend_name, "vault_path": vault_path},
            )
        return SecretStr(value), f"vault:{vault_path}"


class AWSSecretsManagerProvider:
    """Resolve API key from AWS Secrets Manager using `boto3` (optional dependency)."""

    backend_name = "aws"

    def get_api_key(self) -> tuple[SecretStr, str]:
        secret_name = os.getenv("AWS_SECRET_NAME", "").strip()
        region_name = os.getenv("AWS_REGION", "").strip() or None
        secret_field = os.getenv("AWS_SECRET_FIELD", "GOOGLE_API_KEY").strip() or "GOOGLE_API_KEY"

        if not secret_name:
            raise ConfigurationError(
                "SECRET_BACKEND=aws requires AWS_SECRET_NAME to be set.",
                context={"backend": self.backend_name},
            )

        try:
            boto3 = importlib.import_module("boto3")
        except ImportError as exc:
            raise ConfigurationError(
                "SECRET_BACKEND=aws requires the optional 'boto3' package (`pip install boto3`).",
                context={"backend": self.backend_name},
            ) from exc

        try:
            client = boto3.client("secretsmanager", region_name=region_name)
            resp = client.get_secret_value(SecretId=secret_name)
            raw_secret = resp.get("SecretString", "").strip()
            if raw_secret.startswith("{"):
                parsed = json.loads(raw_secret)
                value = str(parsed.get(secret_field) or parsed.get("GEMINI_API_KEY") or "").strip()
            else:
                value = raw_secret
        except Exception as exc:
            raise ConfigurationError(
                f"Failed to read Gemini credential from AWS Secrets Manager: {type(exc).__name__}",
                context={"backend": self.backend_name, "secret_name": secret_name},
            ) from exc

        if not value:
            raise ConfigurationError(
                f"AWS secret '{secret_name}' did not contain a valid API key.",
                context={"backend": self.backend_name, "secret_name": secret_name},
            )
        return SecretStr(value), f"aws:{secret_name}"


def build_secret_provider(backend_name: str = "env") -> SecretProvider:
    """Return the SecretProvider implementation for the configured backend name."""
    normalized = backend_name.strip().lower() or "env"
    if normalized == "env":
        return EnvSecretProvider()
    if normalized == "file":
        return FileSecretProvider()
    if normalized == "vault":
        return VaultSecretProvider()
    if normalized == "aws":
        return AWSSecretsManagerProvider()
    raise ConfigurationError(
        f"Unsupported SECRET_BACKEND '{backend_name}'. Choose from: {sorted(SUPPORTED_SECRET_BACKENDS)}.",
        context={"backend": backend_name},
    )
