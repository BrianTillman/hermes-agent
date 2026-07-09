"""Regression tests for root-owned xAI OAuth profile behavior.

xAI refresh tokens rotate on every refresh.  The default/root profile must be
xAI OAuth's only durable owner; named profiles inherit it and write rotated
chains back to root, but never persist their own ``providers.xai-oauth`` or
``credential_pool.xai-oauth`` islands.
"""

import json

import pytest

from hermes_cli import auth


def _write_store(path, store):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store), encoding="utf-8")


def _read_store(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def profile_and_root(tmp_path, monkeypatch):
    """Wire a profile auth store + a distinct global-root auth store on disk."""
    profile_path = tmp_path / "profiles" / "work" / "auth.json"
    root_path = tmp_path / "root" / "auth.json"

    monkeypatch.setattr(auth, "_auth_file_path", lambda: profile_path)
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: root_path)
    # Keep the pytest write seat belt from matching our tmp root.
    monkeypatch.setenv("HOME", str(tmp_path / "not-the-root"))
    return profile_path, root_path


def test_profile_refresh_writes_only_to_root(profile_and_root):
    """A profile refresh must rotate root and leave no local xAI state."""
    profile_path, root_path = profile_and_root
    _write_store(
        profile_path,
        {
            "version": 1,
            "providers": {},
            "credential_pool": {},
        },
    )
    _write_store(
        root_path,
        {
            "version": 1,
            "providers": {
                "xai-oauth": {
                    "tokens": {
                        "access_token": "old-access",
                        "refresh_token": "old-refresh",
                    }
                }
            },
        },
    )

    rotated = {
        "access_token": "new-access",
        "refresh_token": "new-refresh",
        "token_type": "Bearer",
    }
    auth._save_xai_oauth_tokens(rotated)

    profile = _read_store(profile_path)
    assert "xai-oauth" not in profile.get("providers", {})
    assert "xai-oauth" not in profile.get("credential_pool", {})

    root = _read_store(root_path)
    assert root["providers"]["xai-oauth"]["tokens"]["access_token"] == "new-access"
    assert root["providers"]["xai-oauth"]["tokens"]["refresh_token"] == "new-refresh"


def test_profile_refresh_cleans_existing_local_xai_drift(profile_and_root):
    """A stale profile-local xAI island is removed instead of refreshed."""
    profile_path, root_path = profile_and_root
    _write_store(
        profile_path,
        {
            "version": 1,
            "active_provider": "openrouter",
            "providers": {
                "xai-oauth": {
                    "tokens": {
                        "access_token": "profile-old",
                        "refresh_token": "profile-old-refresh",
                    }
                }
            },
            "credential_pool": {
                "xai-oauth": [
                    {
                        "access_token": "pool-old",
                        "refresh_token": "pool-old-refresh",
                        "source": "device_code",
                    }
                ]
            },
        },
    )
    _write_store(
        root_path,
        {
            "version": 1,
            "providers": {
                "xai-oauth": {
                    "tokens": {
                        "access_token": "root-old",
                        "refresh_token": "root-old-refresh",
                    }
                }
            },
        },
    )

    auth._save_xai_oauth_tokens(
        {"access_token": "root-new", "refresh_token": "root-new-refresh"}
    )

    profile = _read_store(profile_path)
    assert "xai-oauth" not in profile.get("providers", {})
    assert "xai-oauth" not in profile.get("credential_pool", {})
    # active_provider is selection metadata — leave it alone.
    assert profile.get("active_provider") == "openrouter"

    root = _read_store(root_path)
    assert root["providers"]["xai-oauth"]["tokens"]["access_token"] == "root-new"
    assert root["providers"]["xai-oauth"]["tokens"]["refresh_token"] == "root-new-refresh"
    # Root active_provider must not flip on profile refresh writes.
    assert root.get("active_provider") in (None, "")


def test_write_credential_pool_routes_profile_xai_pool_to_root(profile_and_root):
    """Pool writes from profiles update root and clean stale local xAI material."""
    profile_path, root_path = profile_and_root
    _write_store(
        profile_path,
        {
            "version": 1,
            "providers": {"xai-oauth": {"tokens": {}}},
            "credential_pool": {
                "xai-oauth": [{"access_token": "local", "refresh_token": "local-r"}]
            },
        },
    )
    _write_store(root_path, {"version": 1, "providers": {}, "credential_pool": {}})

    auth.write_credential_pool(
        "xai-oauth",
        [
            {
                "access_token": "root-pool-access",
                "refresh_token": "root-pool-refresh",
                "source": "device_code",
            }
        ],
    )

    profile = _read_store(profile_path)
    assert "xai-oauth" not in profile.get("providers", {})
    assert "xai-oauth" not in profile.get("credential_pool", {})

    root = _read_store(root_path)
    assert root["credential_pool"]["xai-oauth"][0]["access_token"] == "root-pool-access"
    assert root["credential_pool"]["xai-oauth"][0]["refresh_token"] == "root-pool-refresh"


def test_write_credential_pool_empty_cleans_only_profile_drift(profile_and_root):
    """An empty profile xAI pool write is cleanup, not root deletion."""
    profile_path, root_path = profile_and_root
    _write_store(
        profile_path,
        {
            "version": 1,
            "providers": {"xai-oauth": {"tokens": {}}},
            "credential_pool": {"xai-oauth": [{"access_token": "local"}]},
        },
    )
    _write_store(
        root_path,
        {
            "version": 1,
            "credential_pool": {
                "xai-oauth": [
                    {
                        "access_token": "root-stays",
                        "refresh_token": "root-refresh-stays",
                    }
                ]
            },
        },
    )

    auth.write_credential_pool("xai-oauth", [])

    profile = _read_store(profile_path)
    assert "xai-oauth" not in profile.get("providers", {})
    assert "xai-oauth" not in profile.get("credential_pool", {})

    root = _read_store(root_path)
    assert root["credential_pool"]["xai-oauth"][0]["access_token"] == "root-stays"


def test_classic_mode_still_saves_to_single_store(tmp_path, monkeypatch):
    """Classic mode (default/root profile) owns xAI auth normally."""
    profile_path = tmp_path / "auth.json"
    monkeypatch.setattr(auth, "_auth_file_path", lambda: profile_path)
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: None)
    _write_store(profile_path, {"version": 1, "providers": {}})

    auth._save_xai_oauth_tokens(
        {"access_token": "a", "refresh_token": "r"}
    )
    store = _read_store(profile_path)
    assert store["providers"]["xai-oauth"]["tokens"]["refresh_token"] == "r"
    assert store["active_provider"] == "xai-oauth"


def test_profile_root_write_failure_does_not_fall_back_to_local(profile_and_root, monkeypatch):
    """If root cannot be updated, do not silently create profile-local xAI."""
    profile_path, root_path = profile_and_root
    _write_store(profile_path, {"version": 1, "providers": {}})
    _write_store(root_path, {"version": 1, "providers": {}})

    real_save = auth._save_auth_store

    def _exploding_save(store, target_path=None):
        if target_path is not None and target_path == root_path:
            raise OSError("simulated root write failure")
        return real_save(store, target_path)

    monkeypatch.setattr(auth, "_save_auth_store", _exploding_save)

    with pytest.raises(OSError, match="simulated root write failure"):
        auth._save_xai_oauth_tokens({"access_token": "a", "refresh_token": "r"})

    profile = _read_store(profile_path)
    assert "xai-oauth" not in profile.get("providers", {})
