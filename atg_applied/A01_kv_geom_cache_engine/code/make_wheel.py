"""Build the pure-Python wheel with optional C source, without setuptools."""
import io
import base64
import hashlib
import zipfile
from pathlib import Path
import sys

version='0.4.0'
prefix='kv_geom_cache-'+version
dist=prefix+'.dist-info/'
wheel=prefix+'-py3-none-any.whl'

def archive(entries):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name,raw in sorted(entries.items()):
            item=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
            item.create_system=3
            item.external_attr=0o100644<<16
            z.writestr(item,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return buf.getvalue()

def build():
    root=Path(__file__).resolve().parent
    pkg=root/'kv_geom_cache'
    entries={'kv_geom_cache/'+p.name:p.read_bytes() for p in pkg.iterdir() if p.suffix in ('.c','.py')}
    assert ('__version__ = "'+version+'"').encode() in entries['kv_geom_cache/__init__.py']
    entries[dist+'METADATA']=(f'Metadata-Version: 2.1\nName: kv-geom-cache\nVersion: {version}\n'
        'Requires-Python: >=3.11\nRequires-Dist: torch\nRequires-Dist: transformers\n\n').encode()
    entries[dist+'WHEEL']=b'Wheel-Version: 1.0\nGenerator: local\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    def record(k,b):
        h=base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()
        return f'{k},sha256={h},{len(b)}\n'
    entries[dist+'RECORD']=(''.join(record(k,b) for k,b in sorted(entries.items()))+dist+'RECORD,,\n').encode()
    return archive(entries)

if __name__=='__main__':
    dest=Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)/wheel
    dest.write_bytes(build())
    assert dest.read_bytes()==build()
    print(dest.name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
