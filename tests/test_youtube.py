"""Prove ripetibili senza contattare YouTube o Discord."""
import io
import json
import tempfile
import time
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import bot
import cerca_base as cb
from youtube_api import Quota, YouTubeError, api_get, pacific_day

LINK = "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AAbc_"
VID = "abcdefghijk"
CID = "UC" + "c" * 22


def snippet(description=LINK):
    return {"title": "TH19", "description": description, "channelId": CID, "channelTitle": "Test",
            "thumbnails": {"high": {"url": "https://i.ytimg.com/vi/abcdefghijk/hqdefault.jpg"}}}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cat = cb.Catalog(self.root)
        self.cfg = {"queries": ["th19"], "creator_min_videos": 1, "creator_pages_per_run": 0, "discover_featured": False}
        self.now = datetime.now(timezone.utc)
        self.api = self.enterContext(patch("youtube_api.api_get"))

    def collect(self, **kw):
        return cb.youtube_collect({**self.cfg, **kw}, self.cat, "test")

    def test_buckets_per_page_and_pacific_day(self):
        state = {"quota": {"day": "2000-01-01", "used": 9000, "searches_blocked": True}}
        q = Quota(state, 1, 2)
        self.assertEqual(q.q["day"], pacific_day())
        self.api.side_effect = [{"items": [], "nextPageToken": "two"}, {"items": [], "nextPageToken": "three"}]
        bot.search_api({"search": {"queries": [{"q": "a", "pages": 3}]}}, state, "k", self.now,
                       timedelta(days=1), q)
        self.assertEqual(q.q["searches"], 2)
        self.assertFalse(q.can("search"))
        self.assertTrue(q.can("videos"))
        self.assertEqual(state["query_runs"], {})

    def test_upgrade_legacy_quota_only_once(self):
        state = {"quota": {"day": pacific_day(), "used": 3568, "searches": 32}}
        for _ in range(2):
            self.assertEqual(Quota(state, 9000).q["used"], 368)
        state = {"quota": {"day": pacific_day(), "used": 2007}}
        self.assertEqual(Quota(state, 9000).q["searches"], 20)

    def test_http_reason_without_secrets(self):
        body = {"error": {"message": "secret", "errors": [{"reason": "commentsDisabled"}]}}
        err = urllib.error.HTTPError("https://example.test?key=secret", 403, "", {}, io.BytesIO(json.dumps(body).encode()))
        with patch("urllib.request.urlopen", side_effect=err), self.assertRaises(YouTubeError) as ctx:
            api_get("commentThreads", {}, "secret")
        self.assertEqual(ctx.exception.reason, "commentsDisabled")
        self.assertNotIn("secret", str(ctx.exception))
        self.assertFalse(ctx.exception.daily)

    def test_failures_do_not_consume_tomorrow_or_wrong_bucket(self):
        for code, reason in [(429, "rateLimitExceeded"), (403, "accessNotConfigured"), (403, "forbidden")]:
            with self.subTest(reason=reason):
                state = {}
                self.api.side_effect = YouTubeError("search", code, reason)
                with self.assertRaises(YouTubeError):
                    Quota(state, 9000).call("search", {}, "k")
                self.assertTrue(Quota(state, 9000).can("search"))

    def test_search_quota_does_not_stop_creators(self):
        self.cat.data["creators"][CID] = {"hits": 1}
        self.api.side_effect = [YouTubeError("search", 403, "quotaExceeded"), {"items": []}]
        self.collect(creator_pages_per_run=1)
        self.assertTrue(self.cat.data["quota_day"]["searches_blocked"])
        self.assertEqual([x.args[0] for x in self.api.call_args_list], ["search", "playlistItems"])
        self.assertIsNone(self.cat.data["last_run"])

    def test_failed_details_and_following_batch_survive_restart(self):
        ids = [f"v{x:010d}" for x in range(52)]
        self.api.side_effect = [{"items": [{"id": {"videoId": v}} for v in ids[:50]]},
                                {"items": [{"id": {"videoId": v}} for v in ids[50:]]},
                                YouTubeError("videos", 503, "backendError")]
        self.assertEqual(self.collect(), 0)
        self.assertEqual(self.api.call_args_list[0].args[1]["part"], "snippet")
        self.cat.save()
        self.cat = cb.Catalog(self.root)
        self.assertEqual(self.cat.data["recheck"], ids)
        self.assertEqual(self.cat.data["seen"], {})
        self.api.side_effect = [{"items": [{"id": ids[0], "snippet": snippet()}]}, {"items": []}]
        self.assertEqual(self.collect(), 1)
        self.assertEqual(self.cat.data["recheck"], [])
        self.assertEqual(self.cat.data["items"][ids[0]]["links"], [[LINK, None]])

    def test_comments_budget_respected_and_retried(self):
        self.cat.data["recheck"] = [VID]
        detail = {"items": [{"id": VID, "snippet": snippet("")}]}
        self.api.side_effect = [detail]
        self.collect(queries=[], max_quota_per_run=1)
        self.assertNotIn(VID, self.cat.data["seen"])
        self.assertEqual(self.cat.data["recheck"], [VID])
        top = {"authorChannelId": {"value": CID}, "textDisplay": LINK}
        self.api.side_effect = [detail, {"items": [{"snippet": {"topLevelComment": {"snippet": top}}}]}]
        self.assertEqual(self.collect(queries=[]), 1)
        self.assertEqual(self.cat.data["quota_day"]["used"], 3)

    def test_disabled_comments_are_not_quota_errors(self):
        self.cat.data["recheck"] = [VID]
        self.api.side_effect = [{"items": [{"id": VID, "snippet": snippet("")}]},
                                YouTubeError("commentThreads", 403, "commentsDisabled")]
        self.collect(queries=[])
        self.assertEqual(self.cat.data["seen"][VID], "none")
        self.assertEqual(self.cat.data["recheck"], [])

    def test_404_uses_uploads_and_does_not_mark_channel_complete(self):
        c = self.cat.data["creators"][CID] = {"hits": 1, "next": "p"}
        self.api.side_effect = [YouTubeError("playlistItems", 404, "playlistNotFound"), {"items": []}]
        self.collect(queries=[], creator_pages_per_run=1)
        self.assertEqual(c["next"], "p")
        self.assertFalse(c.get("done"))
        self.assertGreater(c.pop("retry_after"), time.time())
        self.api.side_effect = [YouTubeError("playlistItems", 404, "playlistNotFound"),
                                {"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "real"}}}]},
                                {"items": []}]
        self.collect(queries=[], creator_pages_per_run=1)
        self.assertEqual(self.api.call_args.args[1]["playlistId"], "real")
        self.assertTrue(c["done"])

    def test_cursor_survives_temporary_failure(self):
        c = self.cat.data["creators"][CID] = {"hits": 1, "next": "p"}
        self.api.side_effect = YouTubeError("playlistItems", 503, "backendError")
        self.collect(queries=[], creator_pages_per_run=1)
        self.assertEqual(c, {"hits": 1, "next": "p"})

    def test_no_fictitious_rechecks(self):
        seen = {VID: ["skip", self.now.date().isoformat()]}
        bot.recheck_skipped({}, seen, "k", self.now, Quota({}, 0), 6, 2)
        self.assertEqual(len(seen[VID]), 2)
        self.api.assert_not_called()

    def test_corrupt_state_is_never_overwritten(self):
        path = self.root / "state.json"
        for text in ("{", "[]", '{"seen":null}'):
            path.write_text(text)
            with self.assertRaises(ValueError):
                bot.load_state(path)
            self.assertEqual(path.read_text(), text)
        path.write_text("{")
        with patch.object(cb, "ADDED_FILE", path), self.assertRaises(ValueError):
            cb.load_added()

    def test_failed_discord_delivery_retried_exactly_once(self):
        path = self.root / "state.json"
        v = bot.Video(VID, "TH19 esports", "", "test", CID, self.now, "test", forward_all=True)
        with (patch.object(bot, "collect_rss", return_value=([v], set(), {})),
              patch.object(bot, "env_value", side_effect=lambda k: "fake" if k == "DISCORD_WEBHOOK_URL" else ""),
              patch.object(bot, "discord_send", side_effect=[RuntimeError("busy"), None]) as send,
              patch.object(bot.time, "sleep")):
            self.assertEqual(bot.run_once({}, path), 1)
            self.assertIn(VID, bot.load_state(path)["pending"])
            self.assertEqual(bot.run_once({}, path, dry_run=True), 0)
            self.assertIn(VID, bot.load_state(path)["pending"])
            self.assertEqual(bot.run_once({}, path), 0)
            self.assertEqual(bot.run_once({}, path), 0)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(bot.load_state(path)["seen"][VID][0], "posted")
