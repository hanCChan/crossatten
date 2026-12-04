"""Filename-only data search; never decode unrelated or protected LoRa IQ."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import os,json,time
from zipfile import ZipFile,BadZipFile

HERE=Path(__file__).resolve().parent
EXPECTED={'tifs_2024_dataset.zip','n210_a_test.h5','rtl-sdr_a_test.h5','rtl_a_test.h5',
          'rtlsdr_a_test.h5','client_5_train.h5','client_6_train.h5','client_5_test.h5','client_6_test.h5'}
SKIP={'.git','node_modules','.venv','.venv-qwen3','.venv-s24-parity','__pycache__','windowsapps',
      '$recycle.bin','system volume information','program files','deliveryoptimization','wpsystem'}

def run():
    start=time.perf_counter();stack=[Path('D:/')];files=directories=0;matches=[];archives=[];errors=[]
    while stack:
        directory=stack.pop()
        try:
            with os.scandir(directory) as it:
                for item in it:
                    if item.is_dir(follow_symlinks=False):
                        if item.name.casefold() not in SKIP and not item.is_symlink():
                            stack.append(Path(item.path));directories+=1
                    elif item.is_file(follow_symlinks=False):
                        files+=1;name=item.name.casefold()
                        if name in EXPECTED:
                            matches.append(dict(path=item.path,bytes=item.stat().st_size))
                        if name.endswith('.zip') and any(s in name for s in ('federated','fed_rffi','tifs_2024')):
                            archives.append(Path(item.path))
        except (PermissionError,OSError) as error:errors.append(dict(path=str(directory),error=type(error).__name__))
    members=[]
    for path in archives:
        try:
            with ZipFile(path) as z:
                members.append(dict(path=str(path),members=[i.filename for i in z.infolist()]))
        except (OSError,BadZipFile):pass
    result=dict(searched_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        files=files,directories=directories,seconds=time.perf_counter()-start,matches=matches,
        archive_candidates=members,inaccessible_directories=errors,directory_exclusions=sorted(SKIP),
        scientific_iq_files_opened=0,protected_shen_iq_opened=False,
        official_data_url='https://ieee-dataport.org/documents/lorafederatedrffidataset',
        official_archive='tifs_2024_dataset.zip',display_size='14.53 GB',dataset_doi='10.21227/nkdv-az07',
        official_code_commit='de6b73fa9624899d6a7dd6d60c232e6028da5815',
        status='CANDIDATES_REQUIRE_IDENTITY_AUDIT' if matches or members else 'BLOCKED_RAW_DATA')
    out=HERE/'evidence';out.mkdir(parents=True,exist_ok=True)
    (out/'S54_LOCAL_SEARCH.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=files,directories=directories,matches=matches,archive_candidates=len(members),status=result['status']),indent=2),flush=True)

if __name__=='__main__':run()
