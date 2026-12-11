import io, zipfile, urllib.request, sys
src=open("/root/autodl-tmp/qll/issue645_garment_snap/peek.py").read()
exec(src[src.index("class HttpFile"):src.index("zf = zipfile")])
URL="https://hf-mirror.com/datasets/wayrise/DexGarmentLab/resolve/main/Garment.zip"
zf=zipfile.ZipFile(io.BufferedReader(HttpFile(URL),buffer_size=1<<20))
for n in zf.namelist():
    if "TNNO_052/" in n: print(n, zf.getinfo(n).file_size)
