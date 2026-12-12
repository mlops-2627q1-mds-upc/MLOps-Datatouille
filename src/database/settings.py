import os

from dotenv import load_dotenv

load_dotenv()


def get_database_url() -> str:
    """
    Read the database URL from the environment.

    Returns:
        The value of the `DATABASE_URL` environment variable.

    Raises:
        RuntimeError: If `DATABASE_URL` is unset or empty.
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not configured")
    return database_url
