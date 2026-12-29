"""Read server configuration without changing the process environment."""

import os
import re
import shlex
from pathlib import Path

from user_analytics.agent.client import ModelClientError
from user_analytics.agent.deepseek_client import DeepSeekClient


_KEYS = {"DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"}
_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=\s*(.*?)\s*$")


def create_server_client(project_directory):
    """Prefer service environment variables, with a project-local dotenv fallback."""
    settings = {key: os.environ[key] for key in _KEYS if key in os.environ}
    source = Path(project_directory) / ".env"
    if source.is_file() and not _KEYS <= settings.keys():
        try:
            lines = source.read_text(encoding="utf-8-sig").splitlines()
            values = {}
            for line in lines:
                entry = _ASSIGNMENT.match(line)
                if entry and entry[1] in _KEYS and entry[1] not in settings:
                    tokens = shlex.split(entry[2], comments=True, posix=True)
                    if len(tokens) != 1 or entry[1] in values:
                        raise ValueError
                    values[entry[1]] = tokens[0]
            settings.update(values)
        except (OSError, ValueError):
            raise ModelClientError("invalid_configuration") from None
    return DeepSeekClient(environ=settings)
