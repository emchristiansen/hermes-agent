"""A Nix install (``distribution: nix``, ``updateMechanism: external``) checks the official stable channel, and the
running install's update check reads the stamped tree its wrapper names in ``HERMES_INSTALL_ROOT``."""

import json
from pathlib import Path

from hermes_cli.source_check import check_for_updates
from hermes_cli.update_channel import CHANNEL_MAIN, CHANNEL_STABLE, default_channel


def _tree(tmp_path: Path, name: str, stamp: dict) -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "install-stamp.json").write_text(json.dumps({"schemaVersion": 2, **stamp}), encoding="utf-8")
    return root


def test_a_nix_external_install_defaults_to_stable(tmp_path):
    root = _tree(tmp_path, "nix", {"distribution": "nix", "updateMechanism": "external"})
    assert default_channel(root) == CHANNEL_STABLE


def test_a_checkout_less_non_nix_tree_still_follows_main(tmp_path):
    root = _tree(tmp_path, "plain", {"updateMechanism": "self"})
    assert default_channel(root) == CHANNEL_MAIN


def test_the_running_install_reads_its_wrappers_root(tmp_path, monkeypatch):
    root = _tree(tmp_path, "store", {"distribution": "nix", "updateMechanism": "external"})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(root))
    monkeypatch.delenv("HERMES_REVISION", raising=False)
    assert check_for_updates(home=home, passive=True)["hermesRoot"] == str(root.resolve())


def test_an_explicit_target_keeps_its_own_root(tmp_path, monkeypatch):
    root = _tree(tmp_path, "store", {"distribution": "nix", "updateMechanism": "external"})
    other = _tree(tmp_path, "other", {"updateMechanism": "self"})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(root))
    assert check_for_updates(install_root=other, home=home, passive=True)["hermesRoot"] == str(other.resolve())
