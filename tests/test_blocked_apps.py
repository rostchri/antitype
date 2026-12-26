"""Blocked-app guard must not be bypassed by invisible characters in macOS app names (26.12.2026:
German System Settings is 'System\\u00adeinstellungen' and the hands clicked straight through it)."""

from __future__ import annotations

import pytest

desktop = pytest.importorskip("antitype.hands.desktop")
normalize_app_name = desktop.normalize_app_name
is_blocked = desktop.is_blocked

BLOCKED = {
    normalize_app_name(x)
    for x in ("Systemeinstellungen", "System Settings", "Terminal", "com.apple.systempreferences", "com.apple.Terminal")
}


@pytest.mark.parametrize(
    "name",
    [
        "System\u00adeinstellungen",  # real localizedName on a German macOS
        "Systemeinstellungen",
        "SYSTEM SETTINGS",
        "System\u00a0Settings",  # no-break space
        "  Terminal ",
    ],
)
def test_name_variants_are_blocked(name: str) -> None:
    assert is_blocked(name, "", BLOCKED)


@pytest.mark.parametrize(
    "bundle_id",
    ["com.apple.systempreferences", "com.apple.systempreferences.GeneralSettings", "COM.APPLE.TERMINAL"],
)
def test_bundle_ids_and_sub_bundles_are_blocked(bundle_id: str) -> None:
    assert is_blocked("Irgendwas", bundle_id, BLOCKED)


@pytest.mark.parametrize(
    ("name", "bundle_id"),
    [
        ("Finder", "com.apple.finder"),
        ("TextEdit", "com.apple.TextEdit"),
        ("Safari", "com.apple.Safari"),
        # prefix without a dot boundary must not match
        ("Fake", "com.apple.systempreferencesX"),
        ("Terminalfoo", "com.example.terminalfoo"),
    ],
)
def test_other_apps_are_not_blocked(name: str, bundle_id: str) -> None:
    assert not is_blocked(name, bundle_id, BLOCKED)


def test_normalize_strips_invisible_and_casefolds() -> None:
    assert normalize_app_name("Schl\u00fcssel\u00adbund\u200bverwaltung") == "schlüsselbundverwaltung"
