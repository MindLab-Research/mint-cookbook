"""External HTTP client wrappers shared by all synth domains.

Combines what used to live in `gaode_client.py` (POI/geocode lookup) and
`llm_client.py` (Novita-served chat completions). Both share the same
.env-loading + retry/cache shape, so they're siblings in one module.
Lifted from `domains/delivery/` to `core/` because delivery, OTA, and
instore all import the same `LLMClient` / `GaodeClient` / loaders.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_GEOCODE_URL = "https://restapi.amap.com/v3/geocode/geo"
BASE_AROUND_URL = "https://restapi.amap.com/v3/place/around"
DEFAULT_NOVITA_URL = "https://api.novita.ai/v3/openai/chat/completions"
DEFAULT_MODEL = "zai-org/glm-5.1"


def load_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_gaode_key(env_path: Path | None = None) -> str:
    key = os.getenv("GAODE_WEB_SERVICE_API_KEY") or os.getenv("GAODE_API_KEY")
    if key:
        return key.strip()
    if env_path is not None:
        values = load_env_file(env_path)
        return (
            values.get("GAODE_WEB_SERVICE_API_KEY")
            or values.get("GAODE_API_KEY")
            or ""
        ).strip()
    return ""


def load_gaode_keys(env_path: Path | None = None) -> tuple[str, str]:
    """Load separate Gaode keys for geocoding and place search.

    Falls back to the legacy single-key configuration so existing runs keep
    working when only GAODE_WEB_SERVICE_API_KEY or GAODE_API_KEY is present.
    """
    values = load_env_file(env_path) if env_path is not None else {}
    legacy = load_gaode_key(env_path)
    geocode_key = (
        os.getenv("GAODE_GEOCODE_API_KEY")
        or values.get("GAODE_GEOCODE_API_KEY")
        or os.getenv("GAODE_WEB_SERVICE_GEOCODE_API_KEY")
        or values.get("GAODE_WEB_SERVICE_GEOCODE_API_KEY")
        or os.getenv("GAODE_GEOCODE_KEY")
        or values.get("GAODE_GEOCODE_KEY")
        or legacy
    )
    search_key = (
        os.getenv("GAODE_SEARCH_API_KEY")
        or values.get("GAODE_SEARCH_API_KEY")
        or os.getenv("GAODE_WEB_SERVICE_SEARCH_API_KEY")
        or values.get("GAODE_WEB_SERVICE_SEARCH_API_KEY")
        or os.getenv("GAODE_SEARCH_KEY")
        or values.get("GAODE_SEARCH_KEY")
        or legacy
    )
    return geocode_key.strip(), search_key.strip()


def load_novita_key(env_path: Path | None = None) -> str:
    key = os.getenv("NOVITA_API_KEY")
    if key:
        return key.strip()
    if env_path is not None:
        return load_env_file(env_path).get("NOVITA_API_KEY", "").strip()
    return ""


def split_location(location: str) -> tuple[float, float]:
    longitude, latitude = location.split(",", 1)
    return float(longitude), float(latitude)


class GaodeClient:
    """Small cached wrapper around Gaode Web Service APIs."""

    def __init__(
        self,
        key: str,
        cache_path: Path,
        geocode_key: str | None = None,
        search_key: str | None = None,
        timeout_sec: int = 20,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.2,
        min_interval_sec: float = 0.35,
    ) -> None:
        self.key = key
        self.geocode_key = (geocode_key if geocode_key is not None else key).strip()
        self.search_key = (search_key if search_key is not None else key).strip()
        self.cache_path = cache_path
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.min_interval_sec = min_interval_sec
        self._last_request_at = 0.0
        self._cache = self._load_cache()
        self.trace: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return bool(self.geocode_key or self.search_key or self.key)

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _cache_key(self, url: str, params: dict[str, Any]) -> str:
        clean_params = {k: v for k, v in params.items() if k != "key"}
        payload = json.dumps(
            {"url": url, "params": clean_params},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _get_json(self, url: str, params: dict[str, Any], api_key: str | None = None) -> dict[str, Any]:
        request_key = (api_key or self.key or "").strip()
        if not request_key:
            raise RuntimeError("Gaode API key is not configured")

        params = {**params, "key": request_key, "output": "JSON"}
        cache_key = self._cache_key(url, params)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            self.trace.append(
                {
                    "source": "cache",
                    "url": url,
                    "params": cached.get("params", {}),
                    "response_summary": _summarize_response(cached.get("response", {})),
                    "raw_response": cached.get("response", {}),
                }
            )
            return self._cache[cache_key]["response"]

        elapsed = time.time() - self._last_request_at
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

        query = urlencode(params)
        full_url = f"{url}?{query}"
        attempts = self.max_retries + 1
        last_error: Exception | None = None
        for idx in range(attempts):
            try:
                with urlopen(full_url, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self._last_request_at = time.time()
                # 高德把并发限流/QPS 超限当成 HTTP 200 + status=0 返回；这类是瞬时
                # 错误，必须重试而不是缓存。否则错误响应会污染缓存并被上层误判为
                # “无 POI / API disabled”，让整条任务硬失败。
                if _is_retryable_api_error(data):
                    last_error = RuntimeError(
                        f"Gaode transient API error: info={data.get('info')} "
                        f"infocode={data.get('infocode')}"
                    )
                    if idx >= self.max_retries:
                        break
                    time.sleep(self.retry_backoff_sec * (2**idx))
                    continue
                self._cache[cache_key] = {
                    "url": url,
                    "params": {k: v for k, v in params.items() if k != "key"},
                    "response": data,
                    "cached_at": int(time.time()),
                }
                self.trace.append(
                    {
                        "source": "network",
                        "url": url,
                        "params": {k: v for k, v in params.items() if k != "key"},
                        "response_summary": _summarize_response(data),
                        "raw_response": data,
                    }
                )
                self._save_cache()
                return data
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                last_error = exc
                if idx >= self.max_retries:
                    break
                time.sleep(self.retry_backoff_sec * (2**idx))
        raise RuntimeError(f"Gaode request failed after {attempts} attempts: {last_error}")

    def geocode(self, address: str, city: str = "") -> dict[str, Any]:
        data = self._get_json(
            BASE_GEOCODE_URL,
            {"address": address, "city": city},
            api_key=self.geocode_key,
        )
        if data.get("status") != "1":
            raise RuntimeError(f"Gaode geocode failed: {data}")
        geocodes = data.get("geocodes") or []
        if not geocodes:
            raise RuntimeError(f"Gaode geocode returned no result for {address}")
        return geocodes[0]

    def search_around(
        self,
        location: str,
        keywords: str,
        radius: int = 5000,
        page_size: int = 25,
        page_num: int = 1,
        sortrule: str = "distance",
    ) -> list[dict[str, Any]]:
        page_size = max(1, min(int(page_size), 25))
        page_num = max(1, min(int(page_num), 100))
        data = self._get_json(
            BASE_AROUND_URL,
            {
                "location": location,
                "keywords": keywords,
                "radius": radius,
                "offset": page_size,
                "page": page_num,
                "extensions": "all",
                "sortrule": sortrule,
            },
            api_key=self.search_key,
        )
        if data.get("status") != "1":
            raise RuntimeError(f"Gaode around search failed: {data}")
        return data.get("pois") or []

    def search_around_all(
        self,
        location: str,
        keywords: str,
        radius: int = 5000,
        max_records: int = 100,
        page_size: int = 25,
        sortrule: str = "distance",
    ) -> list[dict[str, Any]]:
        """Fetch as many POIs as possible within request budget."""
        page_size = max(1, min(int(page_size), 25))
        max_records = max(1, int(max_records))
        max_pages_by_budget = max(1, (max_records + page_size - 1) // page_size)
        max_pages = min(100, max_pages_by_budget)

        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for page_num in range(1, max_pages + 1):
            pois = self.search_around(
                location=location,
                keywords=keywords,
                radius=radius,
                page_size=page_size,
                page_num=page_num,
                sortrule=sortrule,
            )
            if not pois:
                break
            page_added = 0
            for poi in pois:
                poi_id = str(poi.get("id") or "")
                if poi_id and poi_id in seen_ids:
                    continue
                if poi_id:
                    seen_ids.add(poi_id)
                merged.append(poi)
                page_added += 1
                if len(merged) >= max_records:
                    return merged[:max_records]
            # 全页都重复时提前结束，避免无效翻页。
            if page_added == 0:
                break
        return merged[:max_records]

    def normalize_poi(self, poi: dict[str, Any]) -> dict[str, Any]:
        location = poi.get("location") or poi.get("entr_location") or ""
        longitude = latitude = None
        if isinstance(location, str) and "," in location:
            longitude, latitude = split_location(location)
        biz_ext = poi.get("biz_ext") if isinstance(poi.get("biz_ext"), dict) else {}
        return {
            "id": str(poi.get("id") or poi.get("name") or ""),
            "name": str(poi.get("name") or ""),
            "address": str(poi.get("address") or ""),
            "city": str(poi.get("cityname") or ""),
            "district": str(poi.get("adname") or ""),
            "type": str(poi.get("type") or ""),
            "typecode": str(poi.get("typecode") or ""),
            "tag": str(poi.get("tag") or poi.get("atag") or ""),
            "distance": int(poi.get("distance") or 0),
            "rating": _safe_float(biz_ext.get("rating")),
            "cost": _safe_float(biz_ext.get("cost")),
            "open_time": str(biz_ext.get("open_time") or biz_ext.get("opentime2") or ""),
            "longitude": longitude,
            "latitude": latitude,
            "raw": poi,
        }


_RETRYABLE_INFOCODES = {"10021", "10019", "10020", "10004", "10014"}
_RETRYABLE_INFO_KEYWORDS = (
    "CUQPS_HAS_EXCEEDED_THE_LIMIT",
    "QPS",
    "TOO_FREQUENT",
    "OVER_LIMIT",
)


def _is_retryable_api_error(data: dict[str, Any]) -> bool:
    """高德把并发/配额限流当 HTTP 200 + status=0 返回；这类是瞬时错误，应重试。"""
    if data.get("status") == "1":
        return False
    infocode = str(data.get("infocode") or "")
    if infocode in _RETRYABLE_INFOCODES:
        return True
    info = str(data.get("info") or "").upper()
    return any(kw in info for kw in _RETRYABLE_INFO_KEYWORDS)


def _safe_float(value: Any) -> float | None:
    try:
        if value in (None, "", []):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _summarize_response(data: dict[str, Any]) -> dict[str, Any]:
    pois = data.get("pois") or []
    geocodes = data.get("geocodes") or []
    return {
        "status": data.get("status"),
        "info": data.get("info"),
        "infocode": data.get("infocode"),
        "count": data.get("count"),
        "poi_count": len(pois),
        "geocode_count": len(geocodes),
        "sample_names": [poi.get("name") for poi in pois[:5] if isinstance(poi, dict)],
        "sample_geocodes": [
            {
                "formatted_address": geo.get("formatted_address"),
                "location": geo.get("location"),
                "district": geo.get("district"),
            }
            for geo in geocodes[:3]
            if isinstance(geo, dict)
        ],
    }


class LLMClient:
    """OpenAI-compatible Novita chat client with a hard call budget.

    Hard-reject only: any LLM failure (missing API key, budget exhausted,
    HTTP/parse error after retries) raises RuntimeError. There is no
    fallback path — callers that want a task-skip semantic should catch
    the exception at the orchestrator level. All three domains
    (delivery / OTA / instore) rely on this contract.
    """

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        max_calls: int = 100,
        api_url: str | None = None,
        timeout_sec: int = 180,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.5,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("NOVITA_MODEL") or DEFAULT_MODEL
        self.api_url = api_url or os.getenv("NOVITA_API_URL") or DEFAULT_NOVITA_URL
        self.max_calls = max_calls
        self.timeout_sec = timeout_sec
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.1, float(retry_backoff_sec))
        self.calls_made = 0
        self.errors: list[str] = []
        self.trace: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def complete_json(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.api_key:
            self.trace.append(
                {
                    "status": "error_no_api_key",
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                }
            )
            raise RuntimeError("LLM API key missing; hard-reject.")
        if self.calls_made >= self.max_calls:
            message = "LLM call budget exhausted"
            self.errors.append(f"{message}; hard-reject")
            self.trace.append(
                {
                    "status": "error_budget_exhausted",
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                }
            )
            raise RuntimeError(f"{message}; hard-reject.")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False, indent=2),
                },
            ],
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
        }
        req = Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        self.calls_made += 1
        attempts = self.max_retries + 1
        try:
            data: dict[str, Any] = {}
            for idx in range(attempts):
                try:
                    with urlopen(req, timeout=self.timeout_sec) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    break
                except (HTTPError, URLError, TimeoutError) as exc:
                    if idx >= self.max_retries or not _is_retryable_network_error(exc):
                        raise
                    time.sleep(self.retry_backoff_sec * (2**idx))
            content = data["choices"][0]["message"]["content"]
            parsed = _loads_json_object(content)
            self.trace.append(
                {
                    "status": "ok",
                    "call_index": self.calls_made,
                    "attempts": idx + 1,
                    "model": self.model,
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                    "raw_content": content,
                    "parsed_response": parsed,
                }
            )
            return parsed
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            self.errors.append(f"LLM call failed after {attempts} attempts: {exc}")
            self.trace.append(
                {
                    "status": "error_failed",
                    "call_index": self.calls_made,
                    "attempts": attempts,
                    "model": self.model,
                    "error": str(exc),
                    "system_prompt": system_prompt,
                    "user_payload": user_payload,
                }
            )
            raise


def _loads_json_object(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        cleaned = "".join(
            ch for ch in content if ch in "\t\n\r" or ord(ch) >= 32
        )
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            try:
                from json_repair import repair_json

                return json.loads(repair_json(content))
            except Exception:
                raise


def _is_retryable_network_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, URLError):
        return True
    if isinstance(exc, HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    return False
