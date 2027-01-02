"""Interruttori dell'archivio video. Nessuna dipendenza dal player o da Discord."""
import os
import tomllib
from pathlib import Path

CONFIG = Path(__file__).with_name("cerca_attacchi.toml")


def load_war_settings(path=CONFIG):
    """In locale usa il TOML. Su Actions valgono gli stessi consensi espliciti dei job."""
    with open(path, "rb") as file:
        config = tomllib.load(file)
    attacks = config.get("attacchi", {})
    stats = config.get("statistiche", {})
    if os.environ.get("GITHUB_ACTIONS") == "true":
        attacks["enabled"] = os.environ.get("WAR_VIDEO_ENABLED", "").lower() == "true"
        stats["enabled"] = os.environ.get("ARMY_STATS_ENABLED", "").lower() == "true"
    else:
        attacks["enabled"] = attacks.get("enabled") is True
        stats["enabled"] = stats.get("enabled") is True
    stats["enabled"] = attacks["enabled"] and stats["enabled"]
    return attacks, stats
