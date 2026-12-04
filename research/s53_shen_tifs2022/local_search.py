"""Search filenames and dataset-like ZIP member lists without reading other IQ files."""
import os
import json
import time
from pathlib import Path
from zipfile import ZipFile,BadZipFile
from datetime import datetime,timedelta,timezone

HERE=Path(__file__).resolve().parent
OUT=HERE/"evidence"
EXPECTED={"dataset_residential.h5","a.h5","b.h5","c.h5","d.h5","e.h5","f.h5",
          "b_walk.h5","f_walk.h5","moving_office.h5","moving_meeting_room.h5"}
SKIP={".git","node_modules",".venv",".venv-s24-parity","__pycache__","windowsapps","$recycle.bin",
      "system volume information","deliveryoptimization","wusdownloadcache","wpsystem","program files"}
PROJECTS=[Path("D:/paper2"),Path("D:/crossatten"),Path("D:/llm4RF"),Path("D:/data"),Path("D:/shixi")]


def run():
    start=time.perf_counter()
    files=dirs=0
    matches=[]
    archives=[]
    errors=[]
    stack=[Path("D:/")]
    while stack:
        parent=stack.pop()
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    path=Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name.casefold() not in SKIP and not entry.is_symlink():
                            stack.append(path)
                            dirs+=1
                    elif entry.is_file(follow_symlinks=False):
                        files+=1
                        name=entry.name.casefold()
                        if name in EXPECTED and (name=="dataset_residential.h5" or "channel_problem" in str(path).casefold()):
                            matches.append(dict(path=str(path),bytes=entry.stat().st_size))
                        if name.endswith(".zip") and any(t in name for t in ("lora","rffi","dataset","shen")):
                            archives.append(path)
        except (PermissionError,OSError) as e:
            errors.append(dict(path=str(parent),error=type(e).__name__))
    archive_rows=[]
    for path in archives:
        try:
            with ZipFile(path) as z:
                members=[i.filename for i in z.infolist()
                         if Path(i.filename.replace("\\","/")).name.casefold() in EXPECTED
                         and ("dataset_residential" in i.filename.casefold() or "channel_problem" in i.filename.casefold())]
            if members:
                archive_rows.append(dict(path=str(path),bytes=path.stat().st_size,members=members))
        except (OSError,BadZipFile):
            pass
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(searched_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        root="D:/",files=files,directories=dirs,elapsed_seconds=round(time.perf_counter()-start,2),
        directory_exclusions=sorted(SKIP),followed_directory_links=False,raw_iq_payloads_read=0,
        matching_hdf_files=matches,matching_archives=archive_rows,zip_candidates_checked=len(archives),
        inaccessible_directories=len(errors),formal_fits=0)
    (OUT/"S53_LOCAL_SEARCH.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("S53 local filename/archive search",dict(files=files,directories=dirs,
          matching_hdf=len(matches),matching_archives=len(archive_rows)),flush=True)


if __name__=="__main__":
    run()
