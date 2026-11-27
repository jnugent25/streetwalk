import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from serve_quest_scene import RangeHandler


class RangeServerTest(unittest.TestCase):
    def test_partial_suffix_and_unsatisfiable_ranges(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp,'test.rad').write_bytes(b'0123456789')
            server=ThreadingHTTPServer(('127.0.0.1',0),partial(RangeHandler,directory=temp))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_port}/test.rad'
                req=urllib.request.Request(url,headers={'Range':'bytes=3-5'})
                with urllib.request.urlopen(req) as response:
                    self.assertEqual(response.status,206)
                    self.assertEqual(response.headers['Content-Range'],'bytes 3-5/10')
                    self.assertEqual(response.read(),b'345')
                with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=-3'})) as response:
                    self.assertEqual(response.read(),b'789')
                with self.assertRaises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=20-25'}))
                self.assertEqual(exc.exception.code,416)
                exc.exception.close()
            finally:
                server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
