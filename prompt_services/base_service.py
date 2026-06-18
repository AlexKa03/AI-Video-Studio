"""Abstract base class for all external-API service wrappers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod


class BaseService(ABC):
    """
    Provides shared infrastructure for service classes:
    - Named logger
    - Common error-wrapping pattern
    """

    def __init__(self) -> None:
        self._logger = logging.getLogger(self.__class__.__name__)

    # Subclasses may override for health-check / warm-up
    @abstractmethod
    def validate_config(self) -> None:
        """Raise if required configuration is missing."""
        ...
