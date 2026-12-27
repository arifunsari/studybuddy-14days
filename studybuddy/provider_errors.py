"""Provider request errors translated into safe, actionable UI messages."""

from __future__ import annotations

from pydantic import ValidationError


def _error_code(error: Exception) -> str:
    code = getattr(error, "code", None) or getattr(error, "type", None)
    body = getattr(error, "body", None)
    if not code and isinstance(body, dict):
        detail = body.get("error", body)
        if isinstance(detail, dict):
            code = detail.get("code") or detail.get("type")
    return str(code or "").lower()


def provider_error_message(error: Exception, provider: str, model: str) -> str:
    """Return a useful error without exposing request headers or credentials."""
    if isinstance(error, ValidationError):
        return "The model returned data that did not match the expected format. Please try again."
    if isinstance(error, ValueError):
        return str(error)

    provider_label = provider.strip()
    error_name = type(error).__name__.lower()
    status = getattr(error, "status_code", None)
    code = _error_code(error)
    if code in {"insufficient_quota", "billing_hard_limit_reached", "payment_required"} or status == 402:
        return f"{provider_label} reports insufficient API quota or credits. Check the provider project's billing and usage limits."
    if status == 401 or "authentication" in error_name:
        return f"{provider_label} rejected the API key. Check the configured {provider_label} credentials."
    if status == 429 or "ratelimit" in error_name:
        return f"{provider_label} rate limit reached. Wait briefly, then try again."
    if status == 403 or "permissiondenied" in error_name:
        return f"The selected model {model} is not available to this {provider_label} project. Check model access."
    if code in {"model_not_found", "unsupported_model", "model_not_available"} or status == 404 or "notfound" in error_name:
        return f"{provider_label} could not find model {model}. Check that the model ID is supported and enabled."
    if status == 400 or "badrequest" in error_name:
        return f"{provider_label} rejected the request for {model}. Check the model ID and supported request settings."
    if "timeout" in error_name:
        return f"The {provider_label} request timed out. Try again."
    if "connection" in error_name or "connecterror" in error_name:
        return f"Could not connect to {provider_label}. Check network access and provider status."
    return (
        f"{provider_label} / {model} could not complete the request. Check model access, "
        "credentials, and provider connectivity."
    )
