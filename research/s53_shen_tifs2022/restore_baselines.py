"""Restore byte-verified source snapshots already used by prior external baselines."""
from pathlib import Path
import json
from hashlib import sha256
import subprocess
import shutil
import urllib.request
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[2]
STAGE=ROOT/"24-lora-external-audit"
OLD=Path("D:/crossatten/worktrees/s24-lora-external-audit/24-lora-external-audit")
EXEC=Path("D:/crossatten/.execution-s53")


def restore():
    spec=json.loads((STAGE/"UPSTREAM.json").read_text(encoding="utf-8"))
    restored=[]
    for repo in spec["repos"]:
        for item in repo["files"]:
            source=OLD/"_upstream"/repo["repo"]/item["path"]
            target=STAGE/"_upstream"/repo["repo"]/item["path"]
            if target.is_file():
                payload=target.read_bytes()
            elif source.is_file():
                payload=source.read_bytes()
            else:
                url=item["raw_url"]
                if urlsplit(url).hostname!="raw.githubusercontent.com" or repo["commit"] not in url:
                    raise ValueError("Only pinned official GitHub raw URLs are allowed")
                with urllib.request.urlopen(url,timeout=60) as response:
                    payload=response.read()
            if sha256(payload).hexdigest()!=item["sha256"]:
                raise ValueError(f"Archived source changed: {source}")
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and target.read_bytes()!=payload:
                raise ValueError(f"Existing source differs: {target}")
            target.write_bytes(payload)
            restored.append(dict(repository=repo["repo"],commit=repo["commit"],path=item["path"],sha256=item["sha256"]))
    EXEC.mkdir(parents=True,exist_ok=True)
    (EXEC/"S53_RESTORED_UPSTREAM.json").write_text(json.dumps(restored,indent=2)+"\n",encoding="utf-8")
    print("Restored verified upstream source files",len(restored))
    wave=ROOT/"external/WaveMLP-RFF"
    revision="1ade72d0082428db2087633a44ae533f1022ca22"
    if not wave.exists():
        wave.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout",
            "https://github.com/BeechburgPieStar/WaveMLP-RFF.git",str(wave)],check=True)
        subprocess.run(["git","-C",str(wave),"checkout","--detach",revision],check=True)
    head=subprocess.check_output(["git","-C",str(wave),"rev-parse","HEAD"],text=True).strip()
    changed=subprocess.check_output(["git","-C",str(wave),"status","--porcelain","--untracked-files=no"],text=True)
    if head!=revision or changed.strip():
        raise ValueError("WaveMLP checkout must match the clean pinned revision")


if __name__=="__main__":
    restore()
