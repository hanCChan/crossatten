"""Stream the requested experiment archive with existing GitHub authorization.

Uses only the standard library. Credentials stay in memory and are never logged,
stored, or placed in URLs. Large release assets stream from disk without loading
multi-gigabyte ZIPs into RAM.
"""
from audit_common import *
import subprocess
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = 'https://api.github.com/repos/hanCChan/crossatten'
TAG = 's65plus-execution-20261208'


def request_json(method, url, token, value=None, timeout=60):
    body = None if value is None else json.dumps(value).encode('utf-8')
    headers = {'Authorization': 'Bearer '+token,
               'Accept': 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28'}
    if body is not None:
        headers['Content-Type'] = 'application/json'
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode('utf-8'))
    except HTTPError as error:
        content = error.read(2_000_000)
        try:
            parsed = json.loads(content.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = {}
        return error.code, parsed


def upload_file(url, token, path):
    path = Path(path)
    headers = {'Authorization': 'Bearer '+token,
               'Accept': 'application/vnd.github+json',
               'Content-Type': 'application/zip',
               'Content-Length': str(path.stat().st_size),
               'X-GitHub-Api-Version': '2022-11-28'}
    # urllib/http.client streams file-like request bodies in bounded chunks.
    with path.open('rb') as handle:
        request = Request(url, data=handle, headers=headers, method='POST')
        with urlopen(request, timeout=1800) as response:
            return json.loads(response.read().decode('utf-8'))


def upload(path, api_base=None, tag=None):
    paths = [Path(item) for item in path] if isinstance(path, (list, tuple)) else [Path(path)]
    api_base = api_base or API
    tag = tag or TAG
    push_status = EVIDENCE/'GITHUB_PUSH_STATUS.json'
    if not push_status.exists() or read(push_status).get('status') != 'PUSHED':
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json', dict(status='PENDING_SOURCE_COMMIT_NOT_PUSHED', time=now()))
        return

    environment = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    result = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n',
                            cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30)
    if result.returncode:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json', dict(status='PENDING_NO_NONINTERACTIVE_GITHUB_CREDENTIAL', time=now()))
        return
    credentials = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    token = credentials.get('password')
    del result, credentials
    if not token:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json', dict(status='PENDING_NO_EXISTING_GITHUB_AUTHORIZATION', time=now()))
        return

    uploaded = []
    try:
        status, release = request_json('GET', api_base+'/releases/tags/'+tag, token)
        if status == 404:
            completion = read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')
            body = ('Execution evidence for the frozen local S65+ external baseline audit. Scientific acceptance: '
                    + completion['status'] + '. G1-G5 policy does not require matching published accuracy. '
                    'All seeds and finite-budget failures are retained; trusted historical predictions are reused '
                    'with missing weights disclosed. See research/s65_external_audit/FINAL_EXTERNAL_AUDIT.zh-CN.md '
                    'on exp/s65-final-experiment-acceptance. Each ZIP part extracts independently; combine all '
                    'parts for the full archive. Raw IQ and optimizer recovery states are excluded.')
            status, release = request_json('POST', api_base+'/releases', token, dict(
                tag_name=tag,
                target_commitish=read(push_status)['commit'],
                name='S65+ execution evidence; scientific acceptance tracked separately',
                body=body, draft=False, prerelease=True))
        if status < 200 or status >= 300:
            raise RuntimeError('GitHub release API returned HTTP '+str(status))

        for part in paths:
            existing = next((asset for asset in release.get('assets', []) if asset['name'] == part.name), None)
            if existing is None:
                upload_url = release['upload_url'].split('{', 1)[0]
                upload_url += ('&' if '?' in upload_url else '?') + urlencode({'name': part.name})
                existing = upload_file(upload_url, token, part)
            if existing.get('size') != part.stat().st_size:
                raise ValueError('Uploaded archive size differs: '+part.name)
            checksum = digest(part)
            remote_digest = existing.get('digest')
            if remote_digest and remote_digest != 'sha256:'+checksum:
                raise ValueError('GitHub archive digest differs: '+part.name)
            uploaded.append(dict(name=part.name, asset_url=existing['browser_download_url'],
                                  sha256=checksum, bytes=existing['size'],
                                  GitHub_reported_digest=remote_digest))
            write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json', dict(
                status='UPLOADED' if len(uploaded) == len(paths) else 'UPLOADING_PARTS',
                time=now(), release_url=release['html_url'], completed_parts=len(uploaded),
                expected_parts=len(paths), parts=uploaded, raw_IQ_included=False))
    except Exception as error:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json', dict(
            status='PENDING_UPLOAD_FAILED', time=now(), error_type=type(error).__name__,
            error=str(error)[:500], completed_parts=len(uploaded), expected_parts=len(paths),
            parts=uploaded, archive_paths=[str(part) for part in paths]))
    finally:
        del token


if __name__ == '__main__':
    upload(Path(sys.argv[1]))
