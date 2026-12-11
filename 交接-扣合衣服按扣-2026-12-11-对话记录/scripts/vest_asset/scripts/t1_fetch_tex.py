import io, zipfile, urllib.request
src=open("/root/autodl-tmp/qll/issue645_garment_snap/peek.py").read()
exec(src[src.index("class HttpFile"):src.index("zf = zipfile")])
URL="https://hf-mirror.com/datasets/wayrise/DexGarmentLab/resolve/main/Garment.zip"
zf=zipfile.ZipFile(io.BufferedReader(HttpFile(URL),buffer_size=1<<20))
for n in zf.namelist():
    if "TNNO_052/textures/" in n and n.endswith(".png"): open("tex_052/"+n.split("/")[-1],"wb").write(zf.read(n))
