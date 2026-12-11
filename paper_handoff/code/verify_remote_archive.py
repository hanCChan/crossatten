"""Read-only GitHub verification of all expected archive parts; no credentials are saved."""
import json,os,subprocess
from datetime import datetime,timedelta,timezone
from pathlib import Path
from urllib.request import Request,urlopen
from collect_evidence import OUT,ROOT,write_csv,write_json

def main():
    manifest=json.loads((OUT/'sources/research/s65_external_audit/evidence/EXECUTION_ARCHIVE.json').read_text(encoding='utf-8'))
    result=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',cwd=ROOT,
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='never'),capture_output=True,text=True,check=True,timeout=30)
    token=dict(l.split('=',1) for l in result.stdout.splitlines() if '=' in l)['password'];del result
    url='https://api.github.com/repos/hanCChan/crossatten/releases/tags/s65plus-execution-20261208'
    request=Request(url,headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
    with urlopen(request,timeout=45) as response:release=json.loads(response.read())
    assets={a['name']:a for a in release.get('assets',[])};rows=[]
    for p in manifest['parts']:
        name=Path(p['path']).name;a=assets.get(name,{})
        ok=a.get('state')=='uploaded' and a.get('size')==p['bytes'] and a.get('digest')=='sha256:'+p['sha256']
        rows.append(dict(part=p['part'],asset_name=name,expected_bytes=p['bytes'],expected_sha256=p['sha256'],
            remote_state=a.get('state','MISSING'),remote_bytes=a.get('size',''),remote_digest=a.get('digest',''),
            verified=ok,download_url=a.get('browser_download_url','')))
    count=sum(r['verified'] for r in rows)
    legacy=[]
    for name in ('S49_22TX_ARCHIVE_VERIFICATION.json','S50_ARCHIVE_VERIFICATION.json'):
        expected=json.loads((OUT/'sources/research/s65_external_audit/evidence'/name).read_text(encoding='utf-8'))
        asset=assets.get(expected['archive_name'],{})
        ok=asset.get('state')=='uploaded' and asset.get('size')==expected['bytes'] and asset.get('digest')=='sha256:'+expected['sha256']
        legacy.append(dict(name=expected['archive_name'],verified=ok,bytes=asset.get('size',''),
                           expected_bytes=expected['bytes'],sha256=expected['sha256'],GitHub_reported_digest=asset.get('digest',''),
                           url=asset.get('browser_download_url',''),remote_state=asset.get('state','MISSING')))
    write_json('references/LEGACY_OSU_ARCHIVE_VERIFICATION.json',dict(status='PASS' if all(x['verified'] for x in legacy) else 'INCOMPLETE',assets=legacy))
    write_csv('tables/REMOTE_ARCHIVE_PARTS.csv',rows)
    write_json('references/REMOTE_ARCHIVE_VERIFICATION.json',dict(status='PASS' if count==10 else 'INCOMPLETE',
        checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),verified_parts=count,expected_parts=10,
        verified_bytes=sum(r['expected_bytes'] for r in rows if r['verified']),expected_bytes=manifest['bytes'],
        local_manifest_sha256=__import__('hashlib').sha256((OUT/'sources/research/s65_external_audit/evidence/EXECUTION_ARCHIVE.json').read_bytes()).hexdigest(),
        release_url=release['html_url'],legacy_OSU_archives_verified=sum(x['verified'] for x in legacy),
        verification='GitHub asset state, exact byte size, and GitHub-reported SHA-256; no full remote re-download',parts=rows))
    print(json.dumps(dict(verified_parts=count,legacy_archives_verified=sum(x['verified'] for x in legacy),states={r['part']:r['remote_state'] for r in rows})))

if __name__=='__main__':main()
