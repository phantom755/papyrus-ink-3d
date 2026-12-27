"""MIT. Offline hash, download and failure recovery checks with temporary files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import predictor

class Response:
    def __init__(self,data):self.data=data
    def __enter__(self):return self
    def __exit__(self,*exc):pass
    def raise_for_status(self):pass
    def iter_content(self,size):
        yield self.data[:2]
        yield self.data[2:]

def test():
    with TemporaryDirectory()as root:
        d=Path(root)
        field=d/predictor.DEPTH;external=d/'dummy.pth'
        field.write_bytes(b'included')
        correct=b'external'
        sha=hashlib.sha256(correct).hexdigest()
        assets={external.name:(len(correct),sha,'https://example.org/mock')}
        with patch.object(predictor,'DEPTH_SHA',predictor.digest(field)),patch.object(predictor,'ASSETS',assets),patch.object(predictor.requests,'get')as get:
            try:predictor.verified(d)
            except FileNotFoundError:pass
            else:raise AssertionError('missing checkpoint was accepted')
            get.assert_not_called()
            for bad in (b'unexpect',b'x',correct+b'oversize'):
                get.return_value=Response(bad)
                try:predictor.verified(d,True)
                except ValueError:pass
                else:raise AssertionError('bad download was accepted')
                assert not external.exists()and not any(d.glob('*.part'))
            get.return_value=Response(correct)
            assert predictor.verified(d,True)[external.name]==sha
            assert external.read_bytes()==correct
            get.reset_mock()
            assert predictor.verified(d,True)==predictor.verified(d)
            external.write_bytes(b'changed!')
            try:predictor.verified(d,True)
            except ValueError:pass
            else:raise AssertionError('changed checkpoint was accepted')
            assert external.read_bytes()==b'changed!'
            external.write_bytes(correct)
            field.write_bytes(b'invalid')
            try:predictor.verified(d)
            except ValueError:pass
            else:raise AssertionError('changed depth model was accepted')
            get.assert_not_called()
    print('Offline checks, download integrity and recovery passed')
if __name__=='__main__':test()
