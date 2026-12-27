"""MIT. Reject unrelated HTTP failures and missing local downloads."""
from sources import Public,sparse_object
from types import SimpleNamespace
import requests
from unittest.mock import patch
import hashlib
def test():
    root='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
    key='PHerc0211/volumes/test-masked.zarr/0/1/2/3'
    url=root+key
    body=('<Error><Code>NoSuchKey</Code><Key>'+key+'</Key></Error>').encode()
    r=requests.Response()
    r.status_code=404;r._content=body
    assert sparse_object(r,url)
    assert not sparse_object(r,url+'0')
    for bad in (b'<html>Missing</html>',b'',b'</',body.replace(b'NoSuchKey',b'NoSuchBucket'),b'<!DOCTYPE test>'+body,body+b' '*5000):
        r._content=bad
        assert not sparse_object(r,url)
    r._content=body
    fake=Public.__new__(Public)
    fake.zero=bytes(128**3);fake.root=root
    fake.local=SimpleNamespace(client=SimpleNamespace(get=lambda url,timeout:r))
    assert fake.read(key)==fake.zero
    with patch('sources.time.sleep'):
        for code,k,chunk in ((403,key,True),(503,key,True),(404,key,False),(404,key+'4',True)):
            r.status_code=code
            try:fake.read(k,chunk)
            except requests.HTTPError:pass
            else:raise AssertionError('accepted an unrelated error')
        r.status_code=200;r._content=bytes([3])*(128**3)
        try:fake.read(key)
        except OSError:pass
        else:raise AssertionError('accepted a missing checksum')
        r.headers['ETag']=hashlib.md5(r.content,usedforsecurity=False).hexdigest()
        assert fake.read(key)==r.content
    print('Verified explicit Zarr fills, missing keys, errors and checksum handling',flush=True)
if __name__=='__main__':test()
