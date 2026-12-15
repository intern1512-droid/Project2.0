"""Database package for job metadata persistence."""

from app.db.postgres import JobRepository

__all__ = ["JobRepository"]
