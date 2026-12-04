# Usage: remote_gguf_types.py <url> — fetch the GGUF header by HTTP range, tally tensor bytes by type
import struct, sys, urllib.request
from collections import defaultdict
url = sys.argv[1]
req = urllib.request.Request(url, headers={"Range": "bytes=0-%d" % (32 << 20)})
buf = urllib.request.urlopen(req).read()
o = 0
def rd(fmt):
    global o; v = struct.unpack_from("<" + fmt, buf, o); o += struct.calcsize("<" + fmt); return v[0]
def rstr():
    global o; n = rd("Q"); s = buf[o:o+n].decode("utf-8", "replace"); o += n; return s
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rval(t):
    global o
    if t == 8: return rstr()
    if t == 9:
        at = rd("I"); n = rd("Q")
        if at == 8:
            for _ in range(n): rstr()
        else: o += SZ[at] * n
        return None
    o += SZ[t]; return None
assert buf[:4] == b"GGUF"; o = 4; rd("I"); nt = rd("Q"); nkv = rd("Q")
for _ in range(nkv): rstr(); rval(rd("I"))
# ggml type -> (block elems, block bytes)
B = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),10:(256,84),11:(256,110),12:(256,144),
     13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),
     21:(256,110),22:(256,82),23:(256,136),29:(256,56),30:(1,2)}
N = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",
     15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",29:"IQ1_M",30:"BF16"}
tot = defaultdict(int); special = []
for _ in range(nt):
    name = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; t = rd("I"); rd("Q")
    ne = 1
    for d in dims: ne *= d
    be, bb = B[t]; nb = ne // be * bb; tot[N[t]] += nb
    if "per_layer" in name or "engram" in name or name in ("token_embd.weight", "output.weight"): special.append((name, N[t], nb))
T = sum(tot.values())
for k, v in sorted(tot.items(), key=lambda x: -x[1]): print("  %-8s %6.2f GB %5.1f%%" % (k, v/1e9, 100*v/T))
for n, t, b in special: print("  * %s %s %.2f GB" % (n, t, b/1e9))
