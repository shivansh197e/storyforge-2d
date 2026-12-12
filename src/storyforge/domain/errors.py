"""Domain errors - zero infrastructure imports."""
from __future__ import annotations


class StudioPluginError(Exception):
    """Base exception for all studio plugin errors."""

    def __init__(
        self,
        message: str,
        provider: str,
        retryable: bool = False,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.retryable = retryable
        self.details = dict(details) if details is not None else {}

    def __str__(self) -> str:
        return f"{self.message} (provider: {self.provider})"


class ProviderRateLimitError(StudioPluginError):
    """Raised when provider rate limit is exceeded."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, provider, retryable=True, details=details)


class ProviderAuthError(StudioPluginError):
    """Raised when provider authentication fails."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, provider, retryable=False, details=details)


class AssetValidationError(StudioPluginError):
    """Raised when asset validation fails."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, provider, retryable=False, details=details)


class RenderBackendError(StudioPluginError):
    """Raised when render backend fails."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, provider, retryable=False, details=details)


class InvalidStateTransitionError(StudioPluginError):
    """Raised when an invalid state transition is attempted."""

    def __init__(
        self,
        message: str,
        provider: str,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, provider, retryable=False, details=details)