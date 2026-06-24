"""Regression tests for xAI OAuth auth resolution in profile/cron contexts."""

import pytest
from types import SimpleNamespace

from hermes_cli import auth
from hermes_cli import auth_commands
from hermes_cli.auth import AuthError


def test_read_xai_oauth_tokens_uses_credential_pool_when_provider_tokens_empty(monkeypatch):
    """Profile auth can have fresh pool tokens while singleton provider state is empty.

    This mirrors profiled cron after re-auth/credential-pool sync: the xAI
    OAuth credential is usable, but `providers.xai-oauth.tokens` may be empty
    or stale. Treating that as missing auth makes cron keep failing after the
    user has successfully re-authenticated.
    """
    store = {
        "providers": {"xai-oauth": {"tokens": {}, "last_auth_error": {}}},
        "credential_pool": {
            "xai-oauth": [
                {
                    "access_token": "pool-access",
                    "refresh_token": "pool-refresh",
                    "token_type": "Bearer",
                    "last_refresh": "2026-06-03T19:00:00Z",
                }
            ]
        },
    }
    monkeypatch.setattr(auth, "_load_auth_store", lambda: store)
    monkeypatch.setattr(auth, "_load_global_auth_store", lambda: {})

    resolved = auth._read_xai_oauth_tokens(_lock=False)

    assert resolved["tokens"]["access_token"] == "pool-access"
    assert resolved["tokens"]["refresh_token"] == "pool-refresh"
    assert resolved["tokens"]["token_type"] == "Bearer"
    assert resolved["last_refresh"] == "2026-06-03T19:00:00Z"


def test_read_xai_oauth_tokens_uses_global_store_when_profile_state_empty(monkeypatch):
    """A profile/cron process should see root xAI auth after user re-auths there."""
    profile_store = {"providers": {"xai-oauth": {"tokens": {}}}}
    global_store = {
        "providers": {
            "xai-oauth": {
                "tokens": {
                    "access_token": "global-access",
                    "refresh_token": "global-refresh",
                    "token_type": "Bearer",
                },
                "last_refresh": "2026-06-03T19:05:00Z",
            }
        }
    }
    monkeypatch.setattr(auth, "_load_auth_store", lambda: profile_store)
    monkeypatch.setattr(auth, "_load_global_auth_store", lambda: global_store)

    resolved = auth._read_xai_oauth_tokens(_lock=False)

    assert resolved["tokens"]["access_token"] == "global-access"
    assert resolved["tokens"]["refresh_token"] == "global-refresh"
    assert resolved["last_refresh"] == "2026-06-03T19:05:00Z"


def test_read_xai_oauth_tokens_still_requires_usable_tokens(monkeypatch):
    """Fallback should not hide genuinely broken xAI auth state."""
    store = {
        "providers": {"xai-oauth": {"tokens": {}}},
        "credential_pool": {"xai-oauth": [{"access_token": "", "refresh_token": ""}]},
    }
    monkeypatch.setattr(auth, "_load_auth_store", lambda: store)
    monkeypatch.setattr(auth, "_load_global_auth_store", lambda: {})

    with pytest.raises(AuthError) as exc:
        auth._read_xai_oauth_tokens(_lock=False)

    assert exc.value.code == "xai_auth_missing_access_token"
    assert exc.value.relogin_required is True


def test_profile_mode_ignores_stale_local_xai_provider_and_pool(monkeypatch, tmp_path):
    """Named profiles must inherit root xAI even if stale local xAI exists."""
    profile_store = {
        "providers": {
            "xai-oauth": {
                "tokens": {
                    "access_token": "local-bad-access",
                    "refresh_token": "local-bad-refresh",
                }
            }
        },
        "credential_pool": {
            "xai-oauth": [
                {
                    "access_token": "local-pool-access",
                    "refresh_token": "local-pool-refresh",
                }
            ]
        },
    }
    global_store = {
        "providers": {
            "xai-oauth": {
                "tokens": {
                    "access_token": "root-access",
                    "refresh_token": "root-refresh",
                    "token_type": "Bearer",
                },
                "last_refresh": "2026-06-24T16:00:00Z",
            }
        },
        "credential_pool": {
            "xai-oauth": [
                {
                    "access_token": "root-pool-access",
                    "refresh_token": "root-pool-refresh",
                }
            ]
        },
    }
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: tmp_path / "root" / "auth.json")
    monkeypatch.setattr(auth, "_load_auth_store", lambda *args, **kwargs: profile_store)
    monkeypatch.setattr(auth, "_load_global_auth_store", lambda: global_store)

    resolved = auth._read_xai_oauth_tokens(_lock=False)

    assert resolved["tokens"]["access_token"] == "root-access"
    assert resolved["tokens"]["refresh_token"] == "root-refresh"
    assert auth.read_credential_pool("xai-oauth")[0]["access_token"] == "root-pool-access"


def test_profile_auth_add_xai_oauth_is_refused(monkeypatch, tmp_path):
    """A named profile cannot create a local xAI OAuth island."""
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: tmp_path / "root" / "auth.json")

    with pytest.raises(SystemExit) as exc:
        auth_commands.auth_add_command(
            SimpleNamespace(
                provider="xai-oauth",
                auth_type="oauth",
                no_browser=True,
                manual_paste=True,
                timeout=1,
            )
        )

    assert "root-owned" in str(exc.value)
    assert "default profile" in str(exc.value)
