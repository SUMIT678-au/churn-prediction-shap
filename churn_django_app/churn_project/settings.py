"""Minimal Django settings for the churn predictor demo app (no database)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Set these as environment variables on the server (e.g. PythonAnywhere -> WSGI file / Web tab).
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-not-for-production-change-me")
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"
ALLOWED_HOSTS = os.environ.get("DJANGO_ALLOWED_HOSTS", "*").split(",")

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "predictor",
]

MIDDLEWARE = [
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
]

ROOT_URLCONF = "churn_project.urls"

TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [],
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": ["django.template.context_processors.request"]},
}]

WSGI_APPLICATION = "churn_project.wsgi.application"

# No database is used (no models, auth, sessions or admin); user inputs are never stored.
DATABASES = {}

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"     # run `python manage.py collectstatic` when DEBUG=0

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
