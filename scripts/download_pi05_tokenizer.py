#!/usr/bin/env python3
"""Fetch the pinned PaliGemma tokenizer from ModelScope without HF credentials or redirects."""

import argparse
import hashlib
import json
import os
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "AI-ModelScope/paligemma-3b-pt-224"
REVISION = "562e2c1a6316117fb1b22c3fe845db919dd67d15"
DEFAULT_OUTPUT = ROOT / ".cache/pi05/tokenizers/paligemma-modelscope-562e2c1a"
# Digests and lengths from the ModelScope file manifest at the pinned commit.
FILES = {
    "tokenizer.json": (17549604, "ef6773c135b77b834de1d13c75a4c98ab7a3684ffd602d1831e1f1bf5467c563"),
    "tokenizer.model": (4264023, "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"),
    "tokenizer_config.json": (39968, "3259402b1d1802e02417d7bff75a889ec61d359d15be6050a957b307c48edbbe"),
    "special_tokens_map.json": (607, "5ef37093ae4236587b6e8266acb815b46e2db8ce656c66552bfa574d32880405"),
    "added_tokens.json": (24, "7d0bad90030d638a4bf89a82e91206e25f1fbe0012f14bca21666a64b643bc49"),
    "config.json": (1027, "e00c72cdff16296bf1229c3267b99f5247d8c740cae84336866338d64fa7918f"),
}


def require_mirror_url(url):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    allowed = ("modelscope.cn", "modelscope.com", "aliyuncs.com", "alicdn.com")
    if parsed.scheme != "https" or not any(
        host == domain or host.endswith("." + domain) for domain in allowed
    ):
        raise ValueError(f"Refusing non-mirror download host: {host}")


class MirrorRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_mirror_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def valid_file(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download_file(output, name):
    size, digest = FILES[name]
    destination = output / name
    if valid_file(destination, size, digest):
        return name
    query = urllib.parse.urlencode({"Revision": REVISION, "FilePath": name})
    url = f"https://modelscope.cn/api/v1/models/{MODEL}/repo?{query}"
    require_mirror_url(url)
    # urllib does not load HF credentials or use the Hugging Face SDK's endpoint.
    opener = urllib.request.build_opener(MirrorRedirect())
    request = urllib.request.Request(url, headers={"User-Agent": "linker-pi05-tokenizer/1.0"})
    temporary = None
    try:
        with (
            opener.open(request, timeout=60) as response,
            tempfile.NamedTemporaryFile(dir=output, prefix=f".{name}.", delete=False) as stream,
        ):
            temporary = Path(stream.name)
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > size:
                    raise ValueError(f"Unexpected file size from mirror: {name}")
                stream.write(block)
        if not valid_file(temporary, size, digest):
            raise ValueError(f"Mirror file failed size/SHA256 verification: {name}")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for name in executor.map(lambda name: download_file(output, name), FILES):
            print(f"Verified: {name}", flush=True)
    provenance = {
        "source": "modelscope",
        "model": MODEL,
        "revision": REVISION,
        "files": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in FILES.items()},
        "huggingface_revision_equivalence": "Not verified; ModelScope uses its own pinned commit.",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"tokenizer_path": str(output), "verified_files": len(FILES)}, indent=2))


if __name__ == "__main__":
    main()
