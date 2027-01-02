"""Verifica della sospensione senza credenziali, rete o accesso alle cache reali."""
import os
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import cerca_attacchi as ca
import cerca_base as cb
import statistiche as st
from war_settings import load_war_settings


class WarPauseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("network disabled")))
        self.config = self.root / "video.toml"
        self.config.write_text("[attacchi]\nenabled=true\n[statistiche]\nenabled=true\n")
        self.off = self.root / "paused.toml"
        self.off.write_text("[attacchi]\nenabled=false\n[statistiche]\nenabled=false\n")
        self.archive = self.root / "attack_index"

    def run_cli(self, module, *args):
        with patch.object(sys, "argv", [module.__name__, "--archive", str(self.archive), *args]):
            return module.main()

    def test_local_pause_touches_neither_archive_nor_network(self):
        self.archive.mkdir()
        marker = self.archive / "CHANGED"
        marker.write_text("unchanged")
        with (patch.object(ca, "AttackIndex") as archive, patch.object(ca, "stream_info") as player,
              patch.object(ca, "run_index") as index, patch.object(st, "run_stats") as stats):
            for args in [("--index",), ("--image", "test.jpg"), ("--video", "test.mp4")]:
                self.assertEqual(self.run_cli(ca, "--config", str(self.off), *args), 0)
            for action in ("--post", "--preview"):
                self.assertEqual(self.run_cli(st, "--config", str(self.off), action), 0)
            for mock in (archive, player, index, stats):
                mock.assert_not_called()
        self.assertEqual(marker.read_text(), "unchanged")

    def test_actions_requires_explicit_opt_in_even_if_local_config_is_on(self):
        os.environ.update(GITHUB_ACTIONS="true", ARMY_STATS_ENABLED="true")
        for value in ("", "false", "0", "yes"):
            os.environ["WAR_VIDEO_ENABLED"] = value
            self.assertEqual(self.run_cli(ca, "--config", str(self.config), "--index"), 0)
            self.assertEqual(self.run_cli(st, "--config", str(self.config), "--post"), 0)
        self.assertFalse(self.archive.exists())

    def test_old_interactions_receive_only_a_notice(self):
        os.environ.update(GITHUB_ACTIONS="true", INTERACTION_APP_ID="123", INTERACTION_TOKEN="test",
                          INTERACTION_IMAGES='["https://example.invalid/img.png"]')
        with (patch.object(cb, "interaction_reply") as reply, patch.object(cb, "download") as download,
              patch.object(ca, "run_interaction") as search):
            self.assertEqual(self.run_cli(ca, "--interaction"), 0)
            reply.assert_called_once()
            self.assertIn("paused", reply.call_args.args[2])
            self.assertEqual(reply.call_args.args[3], [])
            download.assert_not_called()
            search.assert_not_called()
        self.assertFalse(self.archive.exists())

    def test_command_sync_keeps_bases_and_other_commands(self):
        os.environ["GITHUB_ACTIONS"] = "true"
        current = [{"name": "findattacks", "type": 1, "id": "1"},
                   {"name": "Find attacks on this base", "type": 3, "id": "2"},
                   {"name": "Find attacks on this base", "type": 2, "id": "3"},
                   {"name": "findbase", "type": 1, "id": "4"},
                   {"name": "unrelated", "type": 1, "id": "5"}]

        def discord(method, path, token, body=None):
            if path == "/oauth2/applications/@me":
                return {"id": "123"}
            if method == "GET":
                return current

        with patch.object(cb, "dapi", side_effect=discord) as api:
            self.assertEqual(cb.register_commands("test"), 0)
            calls = api.call_args_list
            self.assertEqual({c.kwargs["body"]["name"] for c in calls if c.args[0] == "POST"},
                             {"findbase", "Find base link", "addbase", "Add to base archive"})
            self.assertEqual([c.args[1] for c in calls if c.args[0] == "DELETE"],
                             ["/applications/123/commands/1", "/applications/123/commands/2"])
            self.assertFalse(any(c.args[0] == "PUT" for c in calls))

    def test_archive_can_resume_without_stats(self):
        os.environ.update(GITHUB_ACTIONS="true", WAR_VIDEO_ENABLED="true")
        with (patch.object(ca.shutil, "which", return_value="ffmpeg"),
              patch.object(ca, "run_index", return_value=0) as index,
              patch.object(st, "run_stats") as stats):
            self.assertEqual(self.run_cli(ca, "--index"), 0)
            self.assertFalse(index.call_args.args[0]["_stats"]["enabled"])
            self.assertEqual(self.run_cli(st, "--post"), 0)
            stats.assert_not_called()
        with patch.object(cb, "dapi", return_value={"id": "123"}) as api:
            self.assertEqual(cb.register_commands("test"), 0)
            self.assertEqual(len([c for c in api.call_args_list if c.args[0] == "POST"]), 6)
            self.assertFalse(any(c.args[0] == "DELETE" for c in api.call_args_list))

    def test_local_and_actions_resume_with_both_flags(self):
        attacks, stats = load_war_settings(self.config)
        self.assertTrue(attacks["enabled"] and stats["enabled"])
        os.environ.update(GITHUB_ACTIONS="true", WAR_VIDEO_ENABLED="true", ARMY_STATS_ENABLED="true")
        with patch.object(st, "run_stats", return_value=0) as post:
            self.assertEqual(self.run_cli(st, "--post"), 0)
            post.assert_called_once()
            self.assertTrue(post.call_args.kwargs["post"])
