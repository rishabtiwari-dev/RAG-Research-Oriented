"""Project-aware API profile management and credential security.

Enforces Sprint 5.5 requirements:
1. Allows explicit selection of project profiles and API keys without printing or logging secrets.
2. Stores secrets exclusively in environment variables or designated secret stores.
3. Provides credential masking (SHA-256 fingerprint prefixes) for all logs, manifests, and reports.
4. Prevents silent model switching when changing profiles.
5. Verifies profile readiness and model compatibility prior to execution.
"""

from dataclasses import dataclass
import hashlib
import logging
import os
import re
from typing import Any, Dict, Mapping, Optional, Union

from src.exceptions import AuthenticationError, ConfigurationMismatchError

logger = logging.getLogger(__name__)

# Standard pricing for Gemini 3.8 Flash (per 1M tokens)
PRICING_GEMINI_FLASH = {
    "prompt_per_million_usd": 0.075,
    "completion_per_million_usd": 0.30,
}


def mask_credential(key: Optional[str]) -> str:
    """Returns a deterministic, non-reversible masked fingerprint for a credential.

    Never returns the raw key or a substring that could leak key material.
    Format: [KEY:sha256:<8-char-hex-prefix>] or [UNSET].
    """
    if not key or not key.strip():
        return "[UNSET]"
    fingerprint = hashlib.sha256(key.strip().encode("utf-8")).hexdigest()[:8]
    return f"[KEY:sha256:{fingerprint}]"


@dataclass(frozen=True)
class ProjectProfile:
    """Immutable configuration profile for an API project and credentials."""
    profile_name: str
    api_key_env_var: str = "GEMINI_API_KEY"
    project_id: Optional[str] = None
    model_name: str = "gemini-3.8-flash"
    description: Optional[str] = None

    def get_api_key(self) -> str:
        """Retrieves raw API key from environment without logging or exposing it.

        Raises:
            AuthenticationError: If the configured environment variable is not set or empty.
        """
        key = os.getenv(self.api_key_env_var)
        # If specific profile env var not found and profile is not default, try fallback to GEMINI_API_KEY
        if (not key or not key.strip()) and self.api_key_env_var != "GEMINI_API_KEY":
            fallback = os.getenv("GEMINI_API_KEY")
            if fallback and fallback.strip():
                logger.info(
                    "[ProfileManager] Profile '%s' env var '%s' not set; using fallback 'GEMINI_API_KEY'.",
                    self.profile_name,
                    self.api_key_env_var,
                )
                key = fallback

        if not key or not key.strip():
            raise AuthenticationError(
                f"API key environment variable '{self.api_key_env_var}' for profile "
                f"'{self.profile_name}' is not set or empty."
            )
        return key.strip()

    def get_masked_key(self) -> str:
        """Returns non-reversible masked fingerprint for the profile's credential."""
        key = os.getenv(self.api_key_env_var)
        if (not key or not key.strip()) and self.api_key_env_var != "GEMINI_API_KEY":
            key = os.getenv("GEMINI_API_KEY")
        return mask_credential(key)

    def to_sanitized_dict(self) -> Dict[str, Any]:
        """Serializes profile to a dictionary with all secrets strictly redacted."""
        return {
            "profile_name": self.profile_name,
            "api_key_env_var": self.api_key_env_var,
            "project_id": self.project_id,
            "model_name": self.model_name,
            "description": self.description,
            "masked_key": self.get_masked_key(),
            "has_credential": bool(os.getenv(self.api_key_env_var) or os.getenv("GEMINI_API_KEY")),
        }


# Standard registered profiles
DEFAULT_PROFILES: Dict[str, ProjectProfile] = {
    "default": ProjectProfile(
        profile_name="default",
        api_key_env_var="GEMINI_API_KEY",
        project_id="default-project",
        model_name="gemini-3.8-flash",
        description="Default Gemini project profile reading GEMINI_API_KEY.",
    ),
    "rag_research": ProjectProfile(
        profile_name="rag_research",
        api_key_env_var="GEMINI_API_KEY_RAG_RESEARCH",
        project_id="rag-research",
        model_name="gemini-3.8-flash",
        description="Dedicated RAG-Research project profile.",
    ),
    "free_tier": ProjectProfile(
        profile_name="free_tier",
        api_key_env_var="GEMINI_API_KEY_FREE",
        project_id="free-tier-project",
        model_name="gemini-3.8-flash",
        description="Free-tier restricted project profile without prepayment billing.",
    ),
}


class ProfileManager:
    """Manages profile resolution, verification, and model invariant enforcement."""

    _registry: Dict[str, ProjectProfile] = dict(DEFAULT_PROFILES)

    @classmethod
    def register_profile(cls, profile: ProjectProfile) -> None:
        """Registers a project profile in the runtime registry."""
        cls._registry[profile.profile_name.lower().strip()] = profile

    @classmethod
    def resolve_profile(
        cls,
        profile_spec: Optional[Union[str, ProjectProfile]] = None,
        expected_model: str = "gemini-3.8-flash",
    ) -> ProjectProfile:
        """Resolves profile identifier to an immutable ProjectProfile.

        Validates that the profile's configured model strictly matches expected_model,
        enforcing research invariant C.6: 'Never silently change the model when switching API profiles.'

        Args:
            profile_spec: Profile name (str) or pre-constructed ProjectProfile. Defaults to 'default'.
            expected_model: Required model identifier for the active experiment.

        Returns:
            Resolved ProjectProfile.

        Raises:
            ConfigurationMismatchError: If profile config specifies an incompatible model.
            ValueError: If profile_spec is invalid or unresolvable.
        """
        if profile_spec is None:
            profile_name = "default"
            profile = cls._registry.get("default", DEFAULT_PROFILES["default"])
        elif isinstance(profile_spec, ProjectProfile):
            profile = profile_spec
        elif isinstance(profile_spec, str):
            clean_name = profile_spec.strip().lower()
            if clean_name in cls._registry:
                profile = cls._registry[clean_name]
            else:
                # Dynamic profile mapping
                env_var = f"GEMINI_API_KEY_{clean_name.upper()}"
                profile = ProjectProfile(
                    profile_name=clean_name,
                    api_key_env_var=env_var,
                    project_id=clean_name,
                    model_name=expected_model,
                    description=f"Dynamically resolved profile for '{clean_name}'.",
                )
        else:
            raise ValueError(f"Invalid profile specification: {type(profile_spec).__name__}")

        # Enforce invariant C.6: Never silently switch models across profiles
        if profile.model_name != expected_model:
            raise ConfigurationMismatchError(
                f"Profile model mismatch! Profile '{profile.profile_name}' is configured for "
                f"model '{profile.model_name}', but active experiment requires '{expected_model}'. "
                f"Model switching across profiles is prohibited by protocol."
            )

        return profile

    @classmethod
    def verify_profile_readiness(
        cls,
        profile: ProjectProfile,
        expected_model: str = "gemini-3.8-flash",
    ) -> Dict[str, Any]:
        """Performs non-network preflight verification of an API profile.

        Verifies:
        - Model identity matches experimental protocol.
        - API key is loaded in environment.
        - Returns sanitized audit summary with masked fingerprints only.
        """
        # 1. Model verification
        if profile.model_name != expected_model:
            raise ConfigurationMismatchError(
                f"Model mismatch in profile '{profile.profile_name}': expected '{expected_model}', "
                f"got '{profile.model_name}'."
            )

        # 2. Key existence check
        try:
            raw_key = profile.get_api_key()
            has_valid_key = len(raw_key) > 10
            masked_fp = profile.get_masked_key()
        except AuthenticationError as err:
            return {
                "status": "MISSING_CREDENTIALS",
                "profile_name": profile.profile_name,
                "api_key_env_var": profile.api_key_env_var,
                "project_id": profile.project_id,
                "model_name": profile.model_name,
                "masked_key": "[UNSET]",
                "error": str(err),
            }

        return {
            "status": "READY",
            "profile_name": profile.profile_name,
            "api_key_env_var": profile.api_key_env_var,
            "project_id": profile.project_id,
            "model_name": profile.model_name,
            "masked_key": masked_fp,
            "has_credential": has_valid_key,
        }


def compute_cost_usd(
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    model_name: str = "gemini-3.8-flash",
) -> Optional[float]:
    """Calculates estimated inference cost in USD from token counts."""
    if prompt_tokens is None and completion_tokens is None:
        return None

    pt = prompt_tokens or 0
    ct = completion_tokens or 0

    cost = (
        (pt * PRICING_GEMINI_FLASH["prompt_per_million_usd"] / 1_000_000.0)
        + (ct * PRICING_GEMINI_FLASH["completion_per_million_usd"] / 1_000_000.0)
    )
    return round(cost, 6)
