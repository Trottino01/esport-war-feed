"""Client comune per le sole letture della YouTube Data API v3."""
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def pacific_day():
    try:
        tz = ZoneInfo("America/Los_Angeles")
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=-8))
    return datetime.now(tz).date().isoformat()


class YouTubeError(RuntimeError):
    def __init__(self, endpoint, code, reason):
        self.code, self.reason = code, reason
        self.daily = reason in {"quotaExceeded", "dailyLimitExceeded", "dailyLimitExceededUnreg"}
        self.config = code == 401 or reason in {
            "accessNotConfigured", "keyInvalid", "ipRefererBlocked", "API_KEY_INVALID",
            "API_KEY_SERVICE_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED", "SERVICE_DISABLED",
        }
        super().__init__(f"YouTube API {endpoint}: HTTP {code} {reason}")


def api_get(endpoint, params, key):
    # Una richiesta per addebito. Mai stampare URL, chiavi o testo grezzo della risposta.
    query = urllib.parse.urlencode({**params, "key": key})
    url = f"https://www.googleapis.com/youtube/v3/{endpoint}?{query}"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            data = json.load(response)
    except urllib.error.HTTPError as err:
        reason = "unknown"
        try:
            error = json.loads(err.read(65536))["error"]
            for item in (error.get("errors") or []) + (error.get("details") or []):
                value = item.get("reason", "")
                if re.fullmatch(r"[A-Za-z0-9_]{1,80}", value) and value != key:
                    reason = value
                    if reason not in ("badRequest", "forbidden", "unknown"):
                        break
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            pass
        raise YouTubeError(endpoint, err.code, reason) from None
    except (OSError, ValueError):
        raise YouTubeError(endpoint, 0, "networkOrInvalidJSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise YouTubeError(endpoint, 0, "invalidResponse")
    return data


class Quota:
    """Limiti distinti di search.list e delle altre letture, per giorno del Pacifico."""

    def __init__(self, state, limit, searches=90, *, field="quota", day=None, per_run=None):
        day = day or pacific_day()
        q = state.get(field) or {}
        if q.get("day") != day:
            q = {"day": day, "used": 0, "searches": 0}
        if q.get("version") != 2:
            # Il vecchio contatore aggregato valeva 100 per pagina. Per il feed
            # senza conteggio esplicito, stimiamo per eccesso le ricerche già fatte.
            used = int(q.get("used", 0))
            if "searches" in q:
                used = max(0, used - 100 * int(q["searches"]))
            else:
                q["searches"] = used // 100
            q.update(version=2, used=used)
        state[field] = self.q = q
        self.limit, self.search_limit = limit, searches
        self.left = limit if per_run is None else per_run
        self.stopped = False

    def can(self, endpoint):
        if self.stopped:
            return False
        if endpoint == "search":
            return not self.q.get("searches_blocked") and self.q["searches"] < self.search_limit
        return self.left > 0 and not self.q.get("reads_blocked") and self.q["used"] < self.limit

    def call(self, endpoint, params, key):
        search = endpoint == "search"
        if not self.can(endpoint):
            raise YouTubeError(endpoint, 0, "localLimit")
        self.q["searches" if search else "used"] += 1
        if not search:
            self.left -= 1
        try:
            return api_get(endpoint, params, key)
        except YouTubeError as err:
            if err.daily:
                self.q["searches_blocked" if search else "reads_blocked"] = True
            elif err.config or err.code in (0, 429) or err.reason in (
                    "userRateLimitExceeded", "rateLimitExceeded", "RATE_LIMIT_EXCEEDED"):
                self.stopped = True  # solo questo giro, mai fino a domani
            raise
