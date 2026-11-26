import hashlib
import json
import os
from pathlib import Path
import requests


def verify_artifact_sha256(
    artifact_path: Path,
    manifest_path: Path | None = None,
) -> bool:
    """Verifies SHA-256 checksum against artifact_checksums.json when present in the model directory."""
    manifest = manifest_path or (artifact_path.parent / "artifact_checksums.json")
    if not manifest.exists():
        return False

    checksums = json.loads(manifest.read_text(encoding="utf-8"))
    expected = checksums.get(artifact_path.name)
    if not expected:
        return False

    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    if digest.lower() != str(expected).lower():
        raise ValueError(
            f"Integrity check failed for model artifact '{artifact_path.name}'"
        )
    return True


def download_model(model_name: str, out_path: Path):
    """
    Download model from PRIVATE GitHub Release using GitHub API.
    """
    token = os.getenv("GH_PAT")
    if not token:
        raise RuntimeError("❌ GH_PAT not set")

    repo = "galaxionx/kp-alert-operational"
    tag = "models-v1"

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
    }

    # 1️⃣ Get release metadata
    release_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    r = requests.get(release_url, headers=headers, timeout=30)
    r.raise_for_status()
    release = r.json()

    # 2️⃣ Find asset
    asset = next(
        (a for a in release.get("assets", []) if a["name"] == model_name),
        None
    )
    if not asset:
        raise RuntimeError(f"❌ Model asset not found: {model_name}")

    # 3️⃣ Download asset (binary stream)
    download_url = asset["url"]
    headers["Accept"] = "application/octet-stream"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with requests.get(download_url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    print(f"✅ Model downloaded: {out_path}")
