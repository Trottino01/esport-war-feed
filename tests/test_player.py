"""Prove dell'archivio attacchi, senza richieste a YouTube."""
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yt_dlp

import cerca_attacchi as ca
import video_source as source
from youtube_api import YouTubeError

VID = "abcdefghijk"
URL = "https://www.youtube.com/watch?v=" + VID
KEY = "yt_" + VID
CFG = {"from_war_feed": False, "_stats": {"enabled": False}}
DETAIL = {"title": "TH19 war", "id": VID, "height": 360, "width": 640, "ext": "mp4",
          "url": "https://example.invalid/media.mp4", "duration": 120, "webpage_url": URL, "extractor": "mock"}


class PlayerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(chdir(self.root))
        self.enterContext(patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("network disabled")))
        self.enterContext(patch.object(yt_dlp.YoutubeDL, "urlopen", side_effect=AssertionError("network disabled")))
        self.ai = ca.AttackIndex(self.root / "archive")
        self.videos = self.ai.meta["videos"]
        self.videos[KEY] = {"url": URL, "status": "todo", "added": time.time()}

    def run_job(self):
        return ca.run_index(CFG, self.ai, self.root / "state.json", 40)

    def test_one_extraction_including_download(self):
        # yt-dlp seleziona il formato. Solo il trasferimento usa un file fittizio.
        def transfer(self, name, info, **kwargs):
            Path(name).write_bytes(b"fixture")
            return True, True
        with (patch.object(yt_dlp.YoutubeDL, "extract_info", return_value=dict(DETAIL)) as load,
              patch.object(yt_dlp.YoutubeDL, "dl", transfer)):
            info = source.stream_info(URL)
            path = source.download_video(info, None, self.root)
            self.assertEqual(Path(path).read_bytes(), b"fixture")
            load.assert_called_once_with(URL, download=False)
            self.assertNotIn("_media", info)

    def test_partial_download_is_never_analyzed(self):
        partial = self.root / "recording.mp4.part"
        partial.write_bytes(b"partial")
        result = {"requested_downloads": [{"filepath": str(partial)}]}
        with patch.object(yt_dlp.YoutubeDL, "process_ie_result", return_value=result):
            with self.assertRaises(RuntimeError):
                source.download_video({"_media": dict(DETAIL)}, None, self.root)

    def test_diagnostic_never_uses_session_or_prints_raw_errors(self):
        secret = "PRIVATE_EXAMPLE"
        os.environ["YT_COOKIES"] = secret
        out = io.StringIO()
        with (patch.object(source.shutil, "which", return_value="deno"),
              patch.object(source.subprocess, "check_output", return_value="deno 2.9"),
              patch.object(yt_dlp, "YoutubeDL") as client, redirect_stdout(out)):
            video = client.return_value.__enter__.return_value
            video.extract_info.side_effect = RuntimeError("Sign in to confirm " + secret)
            self.assertEqual(source.diagnose(VID), 3)
            self.assertNotIn("cookiefile", client.call_args.args[0])
            video.extract_info.assert_called_once_with(URL, download=False)
            video.process_ie_result.assert_not_called()
            self.assertEqual(source.diagnose("https://example.invalid"), 2)
            self.assertEqual(client.call_count, 1)
        self.assertNotIn(secret, out.getvalue())

    def test_metadata_avoids_live_player(self):
        os.environ["YOUTUBE_API_KEY"] = "mock"
        data = {"items": [{"id": VID, "snippet": {"liveBroadcastContent": "upcoming"}}]}
        with patch("youtube_api.api_get", return_value=data) as api, patch.object(ca, "stream_info") as player:
            self.assertEqual(self.run_job(), 0)
            player.assert_not_called()
            self.assertEqual(api.call_count, 1)
            self.assertEqual(self.videos[KEY]["status"], "live")
            self.assertEqual(self.ai.meta["metadata_quota"]["used"], 1)

    def test_api_unavailable_does_not_consume_video_retries(self):
        os.environ["YOUTUBE_API_KEY"] = "mock"
        with (patch("youtube_api.api_get", side_effect=YouTubeError("videos", 403, "quotaExceeded")) as api,
              patch.object(ca, "stream_info", side_effect=ca.Blocked("test")) as player):
            self.assertEqual(self.run_job(), 3)
            self.assertEqual(api.call_count, 1)
            self.assertEqual(player.call_count, 1)
            self.assertFalse(self.videos[KEY].get("tries"))
            self.assertEqual(self.videos[KEY]["status"], "todo")

    def test_block_stops_youtube_only(self):
        self.videos["yt_bcdefghijkl"] = {"url": URL.replace(VID, "bcdefghijkl"), "status": "todo", "added": time.time() - 2}
        local = self.root / "fixture.mp4"
        local.write_bytes(b"test")
        self.videos["file_fixture"] = {"url": str(local), "status": "todo", "added": time.time()-20}
        info = {"src": str(local), "headers": {}, "title": "demo", "duration": 60,
                "date": "", "channel": "", "live": False}
        os.environ["GITHUB_STEP_SUMMARY"] = str(self.root / "report.md")
        with (patch.object(ca, "stream_info", side_effect=[ca.Blocked("test"), info]) as player,
              patch.object(ca, "index_video", return_value=True) as analyze):
            self.assertEqual(self.run_job(), 3)
            self.assertEqual(player.call_count, 2)
            analyze.assert_called_once()
            self.assertIn(URL, (self.root / "report.md").read_text())
            self.assertEqual(self.videos["file_fixture"]["status"], "done")
            self.assertFalse(Path("more_work.txt").exists())
            self.assertEqual(self.run_job(), 0)
            self.assertEqual(player.call_count, 2)

    def test_cooldown_persists_and_increases_then_resets(self):
        with patch.object(ca, "stream_info", side_effect=ca.Blocked("test")) as player:
            for minutes in (45, 90, 180, 360, 360):
                self.assertEqual(self.run_job(), 3)
                self.ai = ca.AttackIndex(self.ai.root)
                delay = self.ai.meta["youtube_retry"]["until"] - time.time()
                self.assertAlmostEqual(delay, minutes*60, delta=3)
                self.assertEqual(self.run_job(), 0)
                self.ai.meta["youtube_retry"]["until"] = 0
            self.assertEqual(player.call_count, 5)
        with (patch.object(yt_dlp.YoutubeDL, "extract_info", return_value=dict(DETAIL)),
              patch.object(ca, "download_video", return_value="mock.mp4"),
              patch.object(ca, "index_video", return_value=True)):
            self.assertEqual(self.run_job(), 0)
            self.assertNotIn("youtube_retry", self.ai.meta)
            self.assertNotIn("example.invalid", json.dumps(self.ai.meta))
            self.assertEqual(self.ai.meta["videos"][KEY]["status"], "done")

    def test_redo_keeps_original_segments_on_block(self):
        os.environ["REDO"] = VID
        self.videos[KEY].update(status="done", segments=1, pos=120)
        self.ai.meta["segments"]["old"] = {"video": KEY, "t0": 80}
        feature = self.ai.root / "feats" / "old.npz"
        feature.write_bytes(b"existing")
        with (patch.object(yt_dlp.YoutubeDL, "extract_info", return_value=dict(DETAIL)),
              patch.object(ca, "download_video", side_effect=ca.Blocked("test"))):
            self.assertEqual(self.run_job(), 3)
        after = ca.AttackIndex(self.ai.root).meta
        self.assertEqual(after["segments"]["old"]["t0"], 80)
        self.assertTrue(after["videos"][KEY]["redo_pending"])
        self.assertEqual(feature.read_bytes(), b"existing")

    def test_redo_requires_a_decodable_file(self):
        os.environ["REDO"] = VID
        self.videos[KEY].update(status="done", segments=1, pos=120)
        self.ai.meta["segments"]["old"] = {"video": KEY, "t0": 80}
        with (patch.object(yt_dlp.YoutubeDL, "extract_info", return_value=dict(DETAIL)),
              patch.object(ca, "download_video", return_value="invalid.mp4"),
              patch.object(ca, "grab", return_value=None) as frame,
              patch.object(ca, "index_video") as index):
            self.assertEqual(self.run_job(), 0)
            frame.assert_called_once_with("invalid.mp4", 0)
            index.assert_not_called()
        after = ca.AttackIndex(self.ai.root).meta
        self.assertIn("old", after["segments"])
        self.assertTrue(after["videos"][KEY]["redo_pending"])
        self.assertEqual(after["videos"][KEY]["status"], "done")

    def test_metadata_checks_duration_and_backfills_missing_start(self):
        os.environ["YOUTUBE_API_KEY"] = "mock"
        data = {"items": [{"id": VID, "snippet": {"liveBroadcastContent": "none"},
                           "contentDetails": {"duration": "PT9H"},
                           "liveStreamingDetails": {"actualStartTime": "2026-01-01T00:00:00Z"}}]}
        with patch("youtube_api.api_get", return_value=data) as api, patch.object(ca, "stream_info") as player:
            self.assertEqual(self.run_job(), 0)
            player.assert_not_called()
            self.assertEqual(api.call_args.args[1]["id"], VID)
            self.assertEqual(self.videos[KEY]["start"], 1767225600)
            self.assertEqual(self.videos[KEY]["status"], "skipped")

    def test_manual_exclusion_survives_redo(self):
        os.environ["REDO"] = "all"
        with patch.object(ca, "stream_info") as probe:
            cfg = dict(CFG, exclude_videos=[VID])
            self.assertEqual(ca.run_index(cfg, self.ai, self.root / "state.json", 40), 0)
            probe.assert_not_called()
        self.assertEqual(self.videos[KEY]["status"], "excluded")
