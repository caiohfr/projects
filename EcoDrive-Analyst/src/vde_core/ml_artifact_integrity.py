from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Any


TRUSTED_ML_ARTIFACT_RELATIVE_PATH = Path("models/powertrain_scenario_ml.joblib")
TRUSTED_ML_MANIFEST_RELATIVE_PATH = Path("models/powertrain_scenario_ml.manifest.json")


class MlArtifactVerificationError(RuntimeError):
    """Raised before deserialization when trusted artifact verification fails."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def trusted_ml_artifact_path(root: str | Path | None = None) -> Path:
    return (Path(root) if root is not None else repository_root()) / TRUSTED_ML_ARTIFACT_RELATIVE_PATH


def trusted_ml_manifest_path(root: str | Path | None = None) -> Path:
    return (Path(root) if root is not None else repository_root()) / TRUSTED_ML_MANIFEST_RELATIVE_PATH


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def load_ml_artifact_manifest(root: str | Path | None = None) -> dict[str, Any]:
    manifest_path = trusted_ml_manifest_path(root)
    if not manifest_path.is_file():
        raise MlArtifactVerificationError(
            "manifest_missing",
            f"Trusted ML artifact manifest is missing: {manifest_path}",
        )
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MlArtifactVerificationError(
            "manifest_invalid",
            f"Trusted ML artifact manifest is invalid: {manifest_path}: {type(exc).__name__}",
        ) from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise MlArtifactVerificationError(
            "manifest_invalid",
            f"Trusted ML artifact manifest has an unsupported schema: {manifest_path}",
        )
    return data


def verify_trusted_ml_artifact(
    *,
    root: str | Path | None = None,
    artifact_path: str | Path | None = None,
    check_runtime: bool = True,
) -> dict[str, Any]:
    """Verify trusted metadata and runtime compatibility without deserializing."""

    trusted_root = Path(root) if root is not None else repository_root()
    manifest = load_ml_artifact_manifest(trusted_root)
    artifact_meta = dict(manifest.get("artifact") or {})
    relative_path = Path(str(artifact_meta.get("path") or ""))
    if relative_path != TRUSTED_ML_ARTIFACT_RELATIVE_PATH:
        raise MlArtifactVerificationError(
            "manifest_invalid",
            "Trusted ML manifest does not declare the canonical artifact path.",
        )

    expected_path = (trusted_root / relative_path).resolve()
    selected_path = Path(artifact_path).resolve() if artifact_path is not None else expected_path
    if selected_path != expected_path:
        raise MlArtifactVerificationError(
            "untrusted_artifact_path",
            f"Artifact path is outside the trusted manifest contract: {selected_path}",
        )
    if not expected_path.is_file():
        raise MlArtifactVerificationError(
            "artifact_missing",
            f"Trusted ML artifact is missing: {expected_path}",
        )

    actual_size = expected_path.stat().st_size
    expected_size = artifact_meta.get("size_bytes")
    if not isinstance(expected_size, int) or actual_size != expected_size:
        raise MlArtifactVerificationError(
            "artifact_size_mismatch",
            f"Trusted ML artifact size mismatch: expected {expected_size}, got {actual_size}.",
        )

    actual_sha256 = _sha256(expected_path)
    expected_sha256 = str(artifact_meta.get("sha256") or "").lower()
    if not expected_sha256 or actual_sha256 != expected_sha256:
        raise MlArtifactVerificationError(
            "artifact_hash_mismatch",
            "Trusted ML artifact SHA-256 does not match the versioned manifest.",
        )

    runtime_result: dict[str, Any] = {
        "checked": check_runtime,
        "python": platform.python_version(),
        "packages": {},
    }
    if check_runtime:
        runtime_meta = dict(manifest.get("validated_runtime") or {})
        required_python = str(runtime_meta.get("python") or "")
        actual_python = f"{platform.python_version_tuple()[0]}.{platform.python_version_tuple()[1]}"
        if required_python != actual_python:
            raise MlArtifactVerificationError(
                "runtime_incompatible",
                f"Trusted ML artifact requires Python {required_python}; found {actual_python}.",
            )
        for distribution, expected_version in dict(runtime_meta.get("packages") or {}).items():
            actual_version = _installed_version(distribution)
            runtime_result["packages"][distribution] = actual_version
            if actual_version != str(expected_version):
                raise MlArtifactVerificationError(
                    "runtime_incompatible",
                    f"Trusted ML artifact requires {distribution}=={expected_version}; "
                    f"found {actual_version or 'not installed'}.",
                )

    return {
        "status": "verified",
        "artifact_path": str(expected_path),
        "manifest_path": str(trusted_ml_manifest_path(trusted_root)),
        "sha256": actual_sha256,
        "size_bytes": actual_size,
        "model_version": manifest.get("model", {}).get("version"),
        "runtime": runtime_result,
    }


def load_verified_ml_artifact(*, root: str | Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Verify the canonical trusted joblib artifact before deserializing it."""

    verification = verify_trusted_ml_artifact(root=root, check_runtime=True)
    import joblib  # type: ignore

    loaded = joblib.load(verification["artifact_path"])
    return loaded, verification


__all__ = [
    "MlArtifactVerificationError",
    "TRUSTED_ML_ARTIFACT_RELATIVE_PATH",
    "TRUSTED_ML_MANIFEST_RELATIVE_PATH",
    "load_ml_artifact_manifest",
    "load_verified_ml_artifact",
    "repository_root",
    "trusted_ml_artifact_path",
    "trusted_ml_manifest_path",
    "verify_trusted_ml_artifact",
]
