"""Local streaming regression test; never contacts GitHub or reads credentials."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
import subprocess
import unittest

from audit_common import digest, read, write
import upload_archive


class UploadHandler(BaseHTTPRequestHandler):
    payload = b''
    routes = []

    def log_message(self, *_args):
        pass

    def send_json(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        type(self).routes.append(('GET', self.path))
        self.send_json(404, {'message': 'Not Found'})

    def do_POST(self):
        size = int(self.headers['Content-Length'])
        body = self.rfile.read(size)
        type(self).routes.append(('POST', self.path))
        if self.path == '/releases':
            self.send_json(201, {'html_url': 'http://local/release',
                                 'upload_url': 'http://127.0.0.1:'+str(self.server.server_port)+'/upload{?name,label}',
                                 'assets': []})
        elif self.path.startswith('/upload?'):
            type(self).payload = body
            self.send_json(201, {'name': 'part.zip', 'size': len(body),
                                 'digest': 'sha256:'+hashlib.sha256(body).hexdigest(),
                                 'browser_download_url': 'http://local/part.zip'})
        else:
            self.send_json(404, {})


class StreamingUploadTests(unittest.TestCase):
    def test_release_asset_stream_and_checksum(self):
        UploadHandler.payload = b''
        UploadHandler.routes = []
        server = ThreadingHTTPServer(('127.0.0.1', 0), UploadHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with TemporaryDirectory() as directory:
                root = Path(directory)
                evidence = root/'evidence'
                results = root/'results'
                evidence.mkdir()
                results.mkdir()
                archive = root/'part.zip'
                expected = bytes(range(256))*1024
                archive.write_bytes(expected)
                write(evidence/'GITHUB_PUSH_STATUS.json', {'status': 'PUSHED', 'commit': 'local'})
                write(results/'EXTERNAL_COMPLETION_CHECK.json', {'status': 'INCOMPLETE_EXTERNAL_QUALIFICATION'})
                with patch.object(upload_archive, 'EVIDENCE', evidence), \
                     patch.object(upload_archive, 'RESULTS', results), \
                     patch.object(upload_archive, 'ROOT', root), \
                     patch.object(upload_archive.subprocess, 'run', return_value=subprocess.CompletedProcess(
                         args=['git'], returncode=0, stdout='protocol=https\nhost=github.com\npassword=local-test-token\n', stderr='')):
                    upload_archive.upload([archive], api_base='http://127.0.0.1:'+str(server.server_port), tag='unit-test')
                record = read(evidence/'GITHUB_ARCHIVE_STATUS.json')
                self.assertEqual(record['status'], 'UPLOADED')
                self.assertEqual(record['completed_parts'], 1)
                self.assertEqual(record['parts'][0]['sha256'], digest(archive))
                self.assertEqual(UploadHandler.payload, expected)
                self.assertEqual([route[0] for route in UploadHandler.routes], ['GET', 'POST', 'POST'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
