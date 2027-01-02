import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import cerca_attacchi as ca
import cerca_base as cb
import statistiche as st

ROOT = Path(__file__).resolve().parents[1]
VID = "abcdefghijk"
LINK = "https://link.clashofclans.com/en?action=OpenLayout&id=TH19%3AHV%3AAbc_"
OTHER = LINK.replace("TH19", "TH18")
THUMB = f"https://i.ytimg.com/vi/{VID}/hqdefault.jpg"


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(chdir(self.root))
        self.idx = cb.Index(self.root / "base_index")
        self.cat = cb.Catalog(self.root / "yt_catalog")
        self.deadline = time.time() + 120
        self.enterContext(patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("network disabled")))

    def test_existing_assets_are_readable(self):
        for folder in ("icone", "cifre", "carte_barra", "equipaggiamenti"):
            files = list((ROOT / folder).glob("*.png"))
            self.assertTrue(files)
            for path in files:
                self.assertIsNotNone(cv2.imread(str(path)), path)
        self.assertTrue(st.load_refs())
        self.assertTrue(ca.war_feed_videos(ROOT / "state.json"))
        for post in cb.load_added()["x"].values():
            self.assertTrue(any(cb.th_of(link) == "TH19" for link in post["links"]))

    def test_html_and_invisible_suffix_in_existing_caches(self):
        dirty = LINK.replace("&id=", "&amp;id=") + "\u2060"
        self.assertEqual(cb.links_with_times("1:20 " + dirty), [[LINK, 80]])
        self.assertEqual(cb.layout_id(dirty), "TH19:HV:Abc_")
        self.assertIsNone(cb.th_of(LINK + "&id=TH18:other"))
        self.assertIsNone(cb.th_of(LINK.replace("OpenLayout", "OpenClanProfile")))
        self.idx.meta["entries"]["tg_key"] = {"link": dirty, "links": [dirty]}
        self.idx.save()
        self.cat.data["items"][VID] = {"links": [[dirty, 80]]}
        self.cat.data["tg_items"]["key"] = {"links": [dirty]}
        self.cat.save()
        cat, idx = cb.Catalog(self.cat.root), cb.Index(self.idx.root)
        self.assertTrue(cat.changed and idx.changed)
        self.assertEqual(idx.meta["entries"]["tg_key"]["link"], LINK)
        self.assertEqual(cat.data["items"][VID]["links"], [[LINK, 80]])
        self.assertEqual(cat.data["tg_items"]["key"]["links"], [LINK])

    def test_real_opencv_index_search_and_capture(self):
        image = np.zeros((720, 1100, 3), dtype=np.uint8)
        border = np.int32([[40, 360], [550, 35], [1060, 360], [550, 685]])
        cv2.fillConvexPoly(image, border, (30, 190, 160))
        rng = np.random.default_rng(42)
        for x, y in rng.integers([240, 230], [850, 490], size=(180, 2)):
            cv2.circle(image, (int(x), int(y)), int(rng.integers(3, 10)), (120, 45, 80), -1)
        raw = cv2.imencode(".jpg", image)[1].tobytes()
        post = {"chan": "demo", "post": 123, "photos": [[123, "https://cdn1.cdn-telegram.org/a", False]],
                "links": [LINK], "bastion_same_post": True, "ts": 1}
        self.cat.data["tg_items"]["demo-123"] = post
        with patch.object(cb, "tg_get", return_value=raw):
            self.assertEqual(cb.index_telegram(self.idx, self.cat, self.deadline), 1)
        self.idx.save()
        restored = cb.Index(self.idx.root)
        entry = restored.meta["entries"]["tg_demo-123-0"]
        jpg = self.idx.root / "bastion_frames" / (entry["bastion_sha"] + ".jpg")
        self.assertIsNotNone(cv2.imread(str(jpg)))
        with patch.object(cb, "download", return_value=raw):
            results, n = cb.search(restored, cb.feats(cb.decode_image(raw)), "TH19")
        self.assertEqual(n, 1)
        self.assertEqual(results[0]["link"], LINK)
        self.assertGreater(results[0]["score"], 12)
        self.assertTrue(results[0]["crop"])
        post["bastion_same_post"] = False
        rejected = {"th": "TH19", "area": entry["area"], "link": LINK}
        cb._bastion_capture(self.idx, "tg", post, rejected, image, post["photos"][0][1])
        self.assertNotIn("bastion_sha", rejected)

    def test_mixed_town_halls_remain_ambiguous(self):
        self.cat.data["items"][VID] = {"links": [[LINK, None], [OTHER, None]], "thumb": THUMB}
        with (patch.object(cb, "download", return_value=b"x"),
              patch.object(cb, "decode_image", return_value=object()),
              patch.object(cb, "play_area_box", return_value=[0, 0, 800, 600]),
              patch.object(cb, "feats", return_value=(np.ones((60, 2)), np.ones((60, 128)), np.ones(60)))):
            cb.index_youtube(self.idx, self.cat, self.deadline)
        entries = self.idx.meta["entries"]
        self.assertTrue(entries[f"yt_{VID}_t"]["video_only"])
        self.assertTrue(entries[f"yt_{VID}_f1"]["guess"])
        self.assertNotIn(f"yt_{VID}_f3", entries)
        self.assertTrue(cb._pick_link([[LINK, 0], [OTHER, 0]], .25, 100)[2])
        self.assertTrue(cb._pick_link([[LINK, 0], [OTHER, 20], [LINK, None]], .25, 100)[2])

    def test_temporary_download_failure_is_retried(self):
        self.cat.data["items"][VID] = {"links": [[LINK, None]], "thumb": THUMB}
        with patch.object(cb, "download", side_effect=TimeoutError) as get:
            cb.index_youtube(self.idx, self.cat, self.deadline)
            cb.index_youtube(self.idx, self.cat, self.deadline)
            self.assertEqual(get.call_count, 1)
            self.assertNotIn("yt_" + VID, self.idx.meta["failed"])
            self.idx.meta["retry_images"]["yt_" + VID] = 0
            cb.index_youtube(self.idx, self.cat, self.deadline)
            self.assertEqual(get.call_count, 2)

    def test_invalid_images_and_paths(self):
        self.assertIsNone(cb.decode_image(b""))
        self.assertIsNone(cb.decode_image(b"not an image"))
        self.assertIsNone(cb._manual_photo("file:../logo.png"))
        with self.assertRaises(ValueError):
            cb.download("file:local.png")

    def test_weekly_rebuild_keeps_working_copy(self):
        self.idx.meta.update(week="previous", entries={"a": {"link": LINK}, "b": {"link": LINK}})
        def partial(new):
            new.meta["entries"]["c"] = {"link": LINK}
            new.partial = new.changed = True
        old = cb.weekly_rebuild(self.idx, partial, self.deadline)
        self.assertEqual(set(old.meta["entries"]), {"a", "b"})
        old = cb.weekly_rebuild(old, lambda new: None, self.deadline)
        self.assertEqual(set(old.meta["entries"]), {"a", "b"})
        self.assertFalse((old.root / "next").exists())
        old.meta["week"] = "previous"
        def complete(new):
            new.meta["entries"].update({"d": {"link": LINK}, "e": {"link": LINK}})
            new.changed = True
        new = cb.weekly_rebuild(old, complete, self.deadline)
        self.assertEqual(set(new.meta["entries"]), {"d", "e"})

    def test_future_versions_fail_closed(self):
        for cls, root, filename, data in [
            (cb.Index, self.idx.root, "meta.json", {"version": 9, "entries": {}}),
            (cb.Catalog, self.cat.root, "catalog.json", {"v": 9, "items": {}, "seen": {}}),
            (ca.AttackIndex, self.root, "meta.json", {"version": 9})]:
            (root / filename).write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                cls(root)
            self.assertEqual(json.loads((root / filename).read_text()), data)

    def test_full_base_cycle_including_cache_restore(self):
        config = self.root / "cfg.toml"
        config.write_text('[cerca_base]\nsearch_channels=["123"]\n[youtube]\nqueries=["TH19"]\n'
                          'discover_featured=false\ncreator_pages_per_run=0\n')
        args = ["cerca_base.py", "--config", str(config), "--catalog", str(self.cat.root),
                "--index", str(self.idx.root)]
        snippet = {"channelId": "UC" + "a"*22, "title": "TH19", "description": LINK,
                   "thumbnails": {"high": {"url": THUMB}}}
        search_result = {"items": [{"id": {"videoId": VID}}]}
        details = {"items": [{"id": VID, "snippet": snippet}]}
        image = np.random.default_rng(2027).integers(0, 256, (330, 400, 3), dtype=np.uint8)
        jpg = cv2.imencode(".jpg", image)[1].tobytes()
        with (patch.object(sys, "argv", args), patch.dict(os.environ, DISCORD_BOT_TOKEN="mock", YOUTUBE_API_KEY="mock"),
              patch.object(cb, "ADDED_FILE", self.root / "added_bases.json"),
              patch.object(cb, "download", return_value=jpg) as download,
              patch.object(cb, "dapi", side_effect=[{"id": "test"}, [], {"id": "test"}, []]) as discord,
              patch("youtube_api.api_get", side_effect=[search_result, search_result, details]) as yt):
            self.assertEqual(cb.main(), 0)
            for root in (self.idx.root, self.cat.root):
                self.assertTrue((root / "CHANGED").exists())
            self.assertEqual(cb.main(), 0)
            self.assertEqual(download.call_count, 1)
            self.assertEqual(yt.call_count, 3)
            self.assertTrue(all(call.args[0] == "GET" for call in discord.call_args_list))
            self.assertEqual(cb.Index(self.idx.root).meta["catalog_counts"]["items"], 1)
            self.assertEqual(cb.Catalog(self.cat.root).data["items"][VID]["links"], [[LINK, None]])
            for root in (self.idx.root, self.cat.root):
                self.assertFalse((root / "CHANGED").exists())

    def test_missing_catalog_never_replaces_index(self):
        self.idx.meta["entries"]["yt_" + VID] = {"link": LINK}
        self.idx.save()
        path = self.idx.root / "meta.json"
        before = path.read_bytes()
        args = ["cerca_base.py", "--catalog", str(self.cat.root), "--index", str(self.idx.root)]
        with patch.object(sys, "argv", args), patch.dict(os.environ, DISCORD_BOT_TOKEN="mock"):
            with self.assertRaisesRegex(RuntimeError, "Catalogo mancante"):
                cb.main()
        self.assertEqual(path.read_bytes(), before)

    def test_blocked_video_keeps_queue_and_removes_cookie(self):
        ai = ca.AttackIndex(self.root / "attack_index")
        title = "Failed to extract any player response"
        self.assertTrue(ca.provider_unavailable(title))
        self.assertTrue(ca.provider_unavailable("Sign in to confirm you’re not a bot"))
        ai.meta["videos"]["yt_"+VID] = {"url": "https://youtu.be/"+VID, "status": "error",
                                       "error": title, "tries": 3, "pos": 30, "added": time.time()}
        Path("more_work.txt").write_text("1")
        with (patch.object(ca, "stream_info", side_effect=ca.Blocked("test")) as probe,
              patch.dict(os.environ, YT_COOKIES="dummy")):
            rc = ca.run_index({"_stats": {"enabled": False}, "from_war_feed": False}, ai, Path("state.json"), 40)
        self.assertEqual(rc, 3)
        self.assertFalse(Path(probe.call_args.args[1]).exists())
        self.assertFalse(Path("more_work.txt").exists())
        video = ca.AttackIndex(ai.root).meta["videos"]["yt_"+VID]
        self.assertEqual((video["status"], video["pos"], video["tries"]), ("retry", 30, 0))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg richiesto")
    def test_local_video_decoding(self):
        src = str(self.root / "sample.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=480x320:r=10:d=2",
                        "-c:v", "mpeg4", src], check=True)
        info = ca.stream_info(src)
        self.assertAlmostEqual(info["duration"], 2, places=1)
        frame = ca.grab(src, .5)
        self.assertEqual(frame.shape, (320, 480, 3))

    def test_statistics_render(self):
        ai = ca.AttackIndex(self.root / "attack_index")
        ai.meta["videos"][VID] = {"status": "done", "added": time.time()}
        cards = ["Dragon", "Balloon", "Archer", "Wizard", "Goblin", "Wall Breaker",
                 "Rage Spell", "Freeze Spell", "Lightning Spell", "Barbarian King", "Archer Queen", "Grand Warden"]
        ai.meta["segments"]["sample"] = {"video": VID, "cards": cards, "counts": [12]+[1]*11,
                                         "stars": 3, "pct": 100, "t0": 0}
        table, why = st.build_table(ai, {"min_attacks": 1, "solo_con_equipaggiamento": False})
        self.assertTrue(table, why)
        image = st.render_table(table)
        self.assertGreater(image.width, 200)
        self.assertEqual(table["groups"][0]["triple"], 100)
