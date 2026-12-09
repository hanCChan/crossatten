"""Publish the final evidence snapshot and stream its independently extracted ZIPs."""
from audit_common import *
from finish_run import archive, push
from upload_archive import upload


def main():
    push()  # Establish the detailed result commit before generating the release.
    parts = archive()
    push()  # Publish the archive manifest and checksums.
    upload(parts)
    push()  # Publish the release-upload status without storing any credentials.
    status = read(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json') if (EVIDENCE/'GITHUB_ARCHIVE_STATUS.json').exists() else {'status': 'PENDING'}
    record = dict(time=now(), phase='EXECUTION_EVIDENCE_ARCHIVED_ACCEPTANCE_SEPARATE',
                  archive=[str(path) for path in parts], archive_upload_status=status,
                  scientific_acceptance=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status'])
    write(EXEC/'REPORTING_STATUS.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
