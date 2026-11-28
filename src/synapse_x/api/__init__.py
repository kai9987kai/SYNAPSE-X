"""Localhost FastAPI server for the SYNAPSE-X interactive research observatory."""

from .server import app, start_server

__all__ = ["app", "start_server"]
