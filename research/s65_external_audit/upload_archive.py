"""Upload the requested experiment archive using existing GitHub authorization.

Credentials are captured only in memory; never logged, stored, or placed in URLs.
"""
from audit_common import *
import subprocess
import requests


def upload(path):
    paths=[Path(p) for p in path] if isinstance(path,(list,tuple)) else [Path(path)]
    push_status=EVIDENCE/'GITHUB_PUSH_STATUS.json'
    if not push_status.exists() or read(push_status).get('status')!='PUSHED':
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json',dict(status='PENDING_SOURCE_COMMIT_NOT_PUSHED',time=now()))
        return
    environment=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='never')
    result=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',cwd=ROOT,env=environment,capture_output=True,text=True,timeout=30)
    if result.returncode:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json',dict(status='PENDING_NO_NONINTERACTIVE_GITHUB_CREDENTIAL',time=now()))
        return
    credential=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
    secret=credential.get('password')
    del result,credential
    if not secret:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json',dict(status='PENDING_NO_EXISTING_GITHUB_AUTHORIZATION',time=now()))
        return
    session=requests.Session()
    session.headers.update({'Authorization':'Bearer '+secret,'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
    del secret
    api='https://api.github.com/repos/hanCChan/crossatten'
    tag='s65plus-execution-20261208'
    try:
        response=session.get(api+'/releases/tags/'+tag,timeout=30)
        if response.status_code==404:
            completion=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')
            body='Execution evidence for the frozen local S65+ external baseline audit. Scientific acceptance: '+completion['status']+'. G1-G5 policy does not require matching published accuracy. All seeds and finite-budget failures are retained; trusted historical predictions are reused with missing weights disclosed. See research/s65_external_audit/FINAL_EXTERNAL_AUDIT.zh-CN.md on exp/s65-final-experiment-acceptance. Each ZIP part extracts independently; combine all parts for the full archive. Raw IQ and optimizer recovery states are excluded.'
            response=session.post(api+'/releases',json=dict(tag_name=tag,target_commitish=read(push_status)['commit'],name='S65+ execution evidence; scientific acceptance tracked separately',body=body,draft=False,prerelease=True),timeout=30)
        response.raise_for_status()
        release=response.json()
        uploaded=[]
        for path in paths:
            existing=next((asset for asset in release.get('assets',[]) if asset['name']==path.name),None)
            if existing is None:
                upload_url=release['upload_url'].split('{',1)[0]
                with path.open('rb') as handle:
                    response=session.post(upload_url,params={'name':path.name},data=handle,headers={'Content-Type':'application/zip'},timeout=(30,1800))
                response.raise_for_status()
                existing=response.json()
            if existing['size']!=path.stat().st_size:
                raise ValueError('Uploaded archive size differs')
            checksum=digest(path)
            remote_digest=existing.get('digest')
            if remote_digest and remote_digest!='sha256:'+checksum:
                raise ValueError('GitHub archive digest differs')
            uploaded.append(dict(asset_url=existing['browser_download_url'],sha256=checksum,bytes=existing['size'],GitHub_reported_digest=remote_digest))
            write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json',dict(status='UPLOADED' if len(uploaded)==len(paths) else 'UPLOADING_PARTS',time=now(),release_url=release['html_url'],parts=uploaded,raw_IQ_included=False))
    except Exception as error:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json',dict(status='PENDING_UPLOAD_FAILED',time=now(),error_type=type(error).__name__,http_status=getattr(getattr(error,'response',None),'status_code',None),archive_paths=[str(p) for p in paths]))
    finally:
        session.close()


if __name__=='__main__':
    upload(Path(sys.argv[1]))
