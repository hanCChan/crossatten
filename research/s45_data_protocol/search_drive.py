"""Read-only filename/size inventory; never opens candidate payloads."""
from pathlib import Path
import argparse, datetime, json, os, time

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='D:/');p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.root).resolve();stack=[str(root)];matches=[];archives=[];errors=[];links=[];files=dirs=0;t=time.time()
    extensions={'.zip','.7z','.rar','.tar','.gz','.tgz','.xz','.bz2','.zst'}
    while stack:
        folder=stack.pop();dirs+=1
        try:
            with os.scandir(folder) as entries:
                for e in entries:
                    try:
                        # FILE_ATTRIBUTE_REPARSE_POINT also covers junctions on Python 3.11.
                        attrs=getattr(e.stat(follow_symlinks=False),'st_file_attributes',0)
                        if e.is_symlink() or attrs & 0x400:links.append(e.path);continue
                        if e.is_dir(follow_symlinks=False):stack.append(e.path);continue
                        if not e.is_file(follow_symlinks=False):continue
                        files+=1;name=e.name.lower();size=e.stat(follow_symlinks=False).st_size
                        reasons=[]
                        if '.sigmf-' in name:reasons.append('sigmf')
                        if name.endswith(('.dat','.bin','.cf32','.cfile','.iq')) and ('iq' in name or 'device' in name or 'lora' in name or 'osu' in name):reasons.append('iq_filename')
                        if size==160000000:reasons.append('expected_record_size_160M')
                        if any(s in name for s in ('osu','lora','diff_receivers')):reasons.append('dataset_name')
                        if reasons:matches.append(dict(path=e.path,bytes=size,reasons=reasons))
                        if Path(name).suffix in extensions:archives.append(dict(path=e.path,bytes=size))
                    except OSError as ex:errors.append(dict(path=e.path,error=str(ex)))
        except OSError as ex:errors.append(dict(path=folder,error=str(ex)))
    result=dict(root=str(root),finished_at=datetime.datetime.now().astimezone().isoformat(),elapsed_seconds=round(time.time()-t,2),
                files=files,directories=dirs,candidates=matches,archives=archives,errors=errors,skipped_reparse_points=links,
                payload_files_opened=0,scope='All readable directories including hidden/system; symlinks/junctions not followed to avoid loops.')
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('root','files','directories','elapsed_seconds')},ensure_ascii=False),flush=True)
    print(f'{len(matches)} candidates; {len(archives)} archives; {len(errors)} access errors; report: {dest}',flush=True)

if __name__=='__main__':main()
