"""Application errors: what went wrong, in application terms.

This module knows nothing about HTTP. The API layer (main.py) decides which status
code and public message each error becomes, so a CLI could map them differently.
"""


class SupportError(Exception):
    """Base class for failures the application expects and can explain."""


class ThreadNotFoundError(SupportError):
    """The thread ID was never issued by this server process (or the process restarted)."""


class ApprovalPendingError(SupportError):
    """The thread is paused on a proposed write; it needs a decision before more chat."""


class NoPendingApprovalError(SupportError):
    """A decision arrived for a thread that is not waiting for one."""


class InvalidDecisionsError(SupportError):
    """The decisions do not match the pending actions (count or allowed type)."""


class ConfigurationError(SupportError):
    """Local model configuration is missing, or the provider rejected it."""


class ProviderUnavailableError(SupportError):
    """The configured model provider could not serve the request right now."""
