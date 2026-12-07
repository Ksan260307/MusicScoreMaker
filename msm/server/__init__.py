"""Local web UI: a FastAPI app serving a Japanese single-page front end (``msm serve``)."""

from .app import ServerSettings, create_app
from .jobs import Job, JobCancelled, JobManager

__all__ = ["ServerSettings", "create_app", "Job", "JobCancelled", "JobManager"]
