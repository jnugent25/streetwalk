"""Serve a local scene with HTTP byte ranges for Spark's paged RAD loader."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import ssl


class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        path = Path(self.translate_path(self.path))
        header = self.headers.get('Range')
        self._remaining = None
        if not header or not path.is_file():
            return super().send_head()
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', header.strip())
        size = path.stat().st_size
        if not match or not any(match.groups()) or size == 0:
            self.send_error(416, 'Invalid byte range')
            return None
        first,last = match.groups()
        if first:
            start=int(first);end=int(last) if last else size-1
        else:
            length=int(last);start=max(0,size-length);end=size-1
        if start >= size or end < start:
            self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers()
            return None
        end=min(end,size-1)
        f=path.open('rb');f.seek(start);self._remaining=end-start+1
        self.send_response(206)
        self.send_header('Content-Type',self.guess_type(str(path)))
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length',str(self._remaining))
        self.end_headers()
        return f

    def copyfile(self, source, outputfile):
        if self._remaining is None:
            return super().copyfile(source,outputfile)
        left=self._remaining
        while left:
            chunk=source.read(min(left,1024*1024))
            if not chunk:break
            outputfile.write(chunk);left-=len(chunk)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8783)
    p.add_argument('--cert');p.add_argument('--key')
    a=p.parse_args()
    if bool(a.cert)!=bool(a.key):p.error('--cert and --key must be provided together')
    server=ThreadingHTTPServer((a.host,a.port),partial(RangeHandler,directory=a.directory))
    if a.cert:
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);context.load_cert_chain(a.cert,a.key);server.socket=context.wrap_socket(server.socket,server_side=True)
    print(f'Serving {Path(a.directory).resolve()} at {"https" if a.cert else "http"}://{a.host}:{a.port}',flush=True)
    server.serve_forever()


if __name__=='__main__':main()
