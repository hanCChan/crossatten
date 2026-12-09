"""Upload the small sealed mechanism archive using existing Git credentials."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
PUB = Path(__file__).resolve().parent / "results"
API = "https://api.github.com/repos/hanCChan/crossatten"
TAG = "s66-osu-no-cfo-20261209"


def request(method, url, token, body=None):
    headers = {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    if body is not None:
        body = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        with urlopen(Request(url, data=body, headers=headers, method=method), timeout=60) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        return error.code, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    archive = json.loads((PUB / "OSU_CFO_ABLATION_ARCHIVE.json").read_text(encoding="utf-8"))
    path = Path(archive["local_path"])
    assert archive["status"] == "LOCAL_ARCHIVE_VERIFIED"
    assert path.stat().st_size == archive["bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == archive["sha256"]
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    remote = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/exp/s65-final-experiment-acceptance"],
                                     cwd=ROOT, env=env, text=True).split()[0]
    assert remote == args.commit, "Push the exact result commit before publishing weights"
    credential = subprocess.run(["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n", cwd=ROOT, env=env,
        capture_output=True, text=True, check=True, timeout=30)
    fields = dict(line.split("=", 1) for line in credential.stdout.splitlines() if "=" in line)
    token = fields["password"]
    del credential, fields
    status, release = request("GET", API + "/releases/tags/" + TAG, token)
    if status == 404:
        body = ("Six registered OSU A2-no-CFO mechanism fits and their six paired S51-C A2 checkpoints. "
                "Includes histories, configs, hashes, packet predictions and supplemental report. "
                "All six fits completed 200 epochs. This development-stage mechanism experiment does not "
                "replace the frozen cross-dataset main table. Raw IQ and optimizer recovery states are excluded. "
                "Archive SHA-256: " + archive["sha256"])
        status, release = request("POST", API + "/releases", token,
            dict(tag_name=TAG, target_commitish=args.commit, name="OSU A2 no-CFO supplemental mechanism experiment",
                 body=body, draft=False, prerelease=True))
    if status not in (200, 201):
        raise RuntimeError("GitHub release API HTTP " + str(status))
    asset = next((a for a in release.get("assets", []) if a["name"] == path.name), None)
    if asset is None:
        url = release["upload_url"].split("{", 1)[0] + "?" + urlencode({"name": path.name})
        headers = {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
                   "Content-Type": "application/zip", "Content-Length": str(path.stat().st_size),
                   "X-GitHub-Api-Version": "2022-11-28"}
        with path.open("rb") as stream:
            with urlopen(Request(url, data=stream, headers=headers, method="POST"), timeout=300) as response:
                asset = json.loads(response.read())
    assert asset["size"] == archive["bytes"], "Remote archive size mismatch"
    assert asset.get("digest") == "sha256:" + archive["sha256"], "Remote SHA-256 missing or mismatched"
    value = dict(status="UPLOADED_VERIFIED", time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        source_commit=args.commit, branch="exp/s65-final-experiment-acceptance", release_url=release["html_url"],
        asset_name=asset["name"], asset_url=asset["browser_download_url"], bytes=asset["size"],
        sha256=archive["sha256"], GitHub_reported_digest=asset["digest"], raw_IQ_included=False)
    (PUB / "OSU_CFO_ABLATION_GITHUB_ARCHIVE_STATUS.json").write_text(
        json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(value))


if __name__ == "__main__":
    main()
