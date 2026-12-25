import hashlib
import json
import os
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = BASE_DIR / "models"


KP_V3_2_RELEASE_ASSETS = (
    "tcn_kp_v3_2_1h.keras",
    "lgbm_kp_v3_2_mean_1h.txt",
    "lgbm_kp_v3_2_q10_1h.txt",
    "lgbm_kp_v3_2_q90_1h.txt",
    "lgbm_kp_v3_2_g1_1h.txt",
    "tcn_kp_v3_2_3h.keras",
    "lgbm_kp_v3_2_mean_3h.txt",
    "lgbm_kp_v3_2_q10_3h.txt",
    "lgbm_kp_v3_2_q90_3h.txt",
    "lgbm_kp_v3_2_g1_3h.txt",
    "tcn_kp_v3_2_6h.keras",
    "lgbm_kp_v3_2_mean_6h.txt",
    "lgbm_kp_v3_2_q10_6h.txt",
    "lgbm_kp_v3_2_q90_6h.txt",
    "lgbm_kp_v3_2_g1_6h.txt",
)


def get_kp_model_version() -> str:
    val = os.getenv("PRISM_KP_MODEL_VERSION", "v3_2").strip().lower()
    return val if val in {"v3_2", "v2_1", "v1"} else "v3_2"


def get_flare_model_version() -> str:
    val = os.getenv("PRISM_FLARE_MODEL_VERSION", "v4_0").strip().lower()
    return val if val in {"v4_0", "v2_5"} else "v4_0"


def get_sep_model_version() -> str:
    val = os.getenv("PRISM_SEP_MODEL_VERSION", "v1_2").strip().lower()
    return val if val in {"v1_2", "off"} else "v1_2"


def get_cme_model_version() -> str:
    val = os.getenv("PRISM_CME_MODEL_VERSION", "v1_2").strip().lower()
    return val if val in {"v1_2", "off"} else "v1_2"


def _load_expected_checksum(
    artifact_name: str,
    models_dir: Path,
    manifest_path: Path | None = None,
) -> str | None:
    manifests: list[Path] = []
    if manifest_path is not None:
        manifests.append(manifest_path)
    else:
        for fname in (
            "artifact_checksums.json",
            "kp_v3_2_checksums.json",
            "kp_v2_1_checksums.json",
            "flare_v4_0_checksums.json",
            "sep_v1_2_checksums.json",
            "cme_v1_2_checksums.json",
        ):
            manifests.append(models_dir / fname)

    for cand in manifests:
        if not cand.exists():
            continue
        try:
            checksums = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        expected = checksums.get(artifact_name)
        if expected:
            return str(expected)
    return None


def verify_artifact_sha256(
    artifact_path: Path,
    manifest_path: Path | None = None,
) -> bool:
    """Verifies SHA-256 checksum against artifact_checksums.json (or subsystem manifests)."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    expected = _load_expected_checksum(
        artifact_path.name,
        artifact_path.parent,
        manifest_path=manifest_path,
    )
    if not expected:
        return False

    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    if digest.lower() != expected.lower():
        raise ValueError(
            f"Integrity check failed for model artifact '{artifact_path.name}'"
        )
    return True


def _stream_download(url: str, headers: dict[str, str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    with requests.get(url, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(out_path)


def _download_from_base_url(model_name: str, out_path: Path, base_url: str) -> None:
    url = f"{base_url.rstrip('/')}/{model_name}"
    token = (
        os.getenv("PRISM_MODEL_TOKEN", "").strip()
        or os.getenv("HF_TOKEN", "").strip()
    )
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    _stream_download(url, headers, out_path)


def download_model(
    model_name: str,
    out_path: Path,
    tag: str | None = None,
    repo: str | None = None,
):
    """Downloads a model artifact via PRISM_MODEL_BASE_URL, GH_PAT, GITHUB_TOKEN, or public GitHub Release."""
    base_url = os.getenv("PRISM_MODEL_BASE_URL", "").strip()
    if base_url:
        _download_from_base_url(model_name, out_path, base_url)
        print(f"Model downloaded from base URL: {out_path}")
        return

    target_repo = (
        repo
        or os.getenv("PRISM_MODEL_REPO", "").strip()
        or "galaxionx/prism-backend"
    )
    target_tag = (
        tag
        or os.getenv("PRISM_MODEL_RELEASE_TAG", "").strip()
        or "models-v2"
    )
    token = (
        os.getenv("GH_PAT", "").strip()
        or os.getenv("GITHUB_TOKEN", "").strip()
    )

    if token:
        headers = {
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
        }
        release_url = f"https://api.github.com/repos/{target_repo}/releases/tags/{target_tag}"
        r = requests.get(release_url, headers=headers, timeout=30)
        r.raise_for_status()
        release = r.json()

        asset = next(
            (a for a in release.get("assets", []) if a["name"] == model_name),
            None,
        )
        if not asset:
            raise RuntimeError(
                f"Model asset '{model_name}' not found in release {target_repo}@{target_tag}"
            )
        headers["Accept"] = "application/octet-stream"
        _stream_download(asset["url"], headers, out_path)
        print(f"Model downloaded via GitHub API: {out_path}")
        return

    public_url = f"https://github.com/{target_repo}/releases/download/{target_tag}/{model_name}"
    _stream_download(public_url, {}, out_path)
    print(f"Model downloaded via public release URL: {out_path}")


def ensure_artifact(
    model_name: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
    manifest_path: Path | None = None,
) -> Path:
    """Resolves local artifact or downloads via configured release/base URL, then enforces SHA-256."""
    artifact_path = models_dir / model_name
    if not artifact_path.exists():
        download_model(model_name, artifact_path)
    verify_artifact_sha256(artifact_path, manifest_path=manifest_path)
    return artifact_path
