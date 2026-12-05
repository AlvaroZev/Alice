"""Errors that the API maps to HTTP responses."""

from __future__ import annotations


class AgentError(Exception):
    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFound(AgentError):
    status_code = 404


class ConfirmationRequired(AgentError):
    status_code = 428


class ResourceBusy(AgentError):
    status_code = 409


class InsufficientVRAM(AgentError):
    status_code = 507
