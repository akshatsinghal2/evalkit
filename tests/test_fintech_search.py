import io
import json
import urllib.parse

from targets import fintech_search


def test_adapter_maps_api_hits_to_urls(monkeypatch):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append(url)
        hits = [{"url": "https://a"}, {"url": "https://a"}, {"url": "https://b"}]
        return io.BytesIO(json.dumps({"results": hits}).encode())

    monkeypatch.setattr(fintech_search.urllib.request, "urlopen", fake_urlopen)
    out = fintech_search.VARIANTS["no_rerank"]("रिफंड कैसे करें")

    assert out.retrieved == ["https://a", "https://a", "https://b"]  # evaluators dedupe
    params = urllib.parse.parse_qs(urllib.parse.urlsplit(calls[0]).query)
    assert params == {"q": ["रिफंड कैसे करें"], "k": ["40"], "top_n": ["40"], "rerank": ["false"]}
