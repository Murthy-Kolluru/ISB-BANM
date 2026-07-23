"""
Application Configuration
=========================

Centralises application settings and secure secret management.

Local development:
    The OpenAI API key is read from a local `.env` file.

Streamlit Community Cloud:
    The API key is read from Streamlit Secrets.

Never place an API key directly inside Python code or commit it to GitHub.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import streamlit as st
from dotenv import load_dotenv


# Load variables from a local `.env` file when one exists.
load_dotenv()


# ---------------------------------------------------------------------------
# Default application settings
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gpt-5.6-luna"
DEFAULT_APP_NAME = "Agentic AI Marketing Analyst"


@dataclass(frozen=True)
class AppSettings:
    """Immutable application configuration."""

    app_name: str
    openai_model: str
    openai_api_key: str | None


def _clean_secret(value: object | None) -> str | None:
    """Convert a possible secret value into a clean string."""

    if value is None:
        return None

    cleaned_value = str(value).strip()
    return cleaned_value or None


def _read_streamlit_secret(secret_name: str) -> str | None:
    """
    Safely read a value from Streamlit Secrets.

    During local development, a Streamlit secrets file may not exist.
    That expected condition should not stop the application.
    """

    try:
        return _clean_secret(st.secrets.get(secret_name))
    except (FileNotFoundError, KeyError):
        return None


def get_openai_api_key() -> str | None:
    """
    Retrieve the OpenAI API key securely.

    Priority
    --------
    1. Streamlit Secrets, used during cloud deployment.
    2. Environment variables, including the local `.env` file.
    """

    streamlit_key = _read_streamlit_secret("OPENAI_API_KEY")

    if streamlit_key:
        return streamlit_key

    return _clean_secret(os.getenv("OPENAI_API_KEY"))


def get_openai_model() -> str:
    """
    Return the configured OpenAI model.

    The model can be changed without modifying Python code by defining
    OPENAI_MODEL in `.env` or Streamlit Secrets.
    """

    streamlit_model = _read_streamlit_secret("OPENAI_MODEL")

    if streamlit_model:
        return streamlit_model

    environment_model = _clean_secret(os.getenv("OPENAI_MODEL"))

    return environment_model or DEFAULT_MODEL


def get_settings() -> AppSettings:
    """Return the complete application configuration."""

    return AppSettings(
        app_name=DEFAULT_APP_NAME,
        openai_model=get_openai_model(),
        openai_api_key=get_openai_api_key(),
    )