import struct, sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
p = sys.argv[1] if len(sys.argv)>1 else r"C:\Users\eren\.cache\huggingface\hub\models--LiquidAI--LFM3-1.7B-GGUF\snapshots\cd0c74c575b5c416f3011b5b4c298077f26ca8c2\LFM3-1.7B-QAD-Q4_0.gguf"
f=open(p,'rb')
magic=f.read(4); print("magic",magic)
ver,=struct.unpack('<I',f.read(4)); print("ver",ver)
ntensors,=struct.unpack('<Q',f.read(8)); nkv,=struct.unpack('<Q',f.read(8))
print("ntensors",ntensors,"nkv",nkv)
def rs():
    n,=struct.unpack('<Q',f.read(8)); return f.read(n).decode('utf-8',errors='replace')
def rv(t):
    fm={0:('<B',1),1:('<b',1),2:('<H',2),3:('<h',2),4:('<I',4),5:('<i',4),6:('<f',4),7:('<B',1),10:('<d',8),12:('<q',8)}
    if t in fm:
        fmt,sz=fm[t]; return struct.unpack(fmt,f.read(sz))[0]
    if t==8: return rs()
    if t==9:
        et,=struct.unpack('<I',f.read(4)); n,=struct.unpack('<Q',f.read(8)); return [rv(et) for _ in range(n)]
    raise Exception("t %d"%t)
K={}
for i in range(nkv):
    k=rs(); t,=struct.unpack('<I',f.read(4)); v=rv(t); K[k]=v
for k,v in K.items():
    if isinstance(v,list) and len(v)>20 and not k.startswith("lfm3.atten"): v=str(v[:20])+"...(%d)"%len(v)
    print("KV",k,"=",v)
TYPES={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
for i in range(ntensors):
    n=rs(); nd,=struct.unpack('<I',f.read(4)); dims=struct.unpack('<%dQ'%nd,f.read(8*nd)); t,=struct.unpack('<I',f.read(4)); off,=struct.unpack('<Q',f.read(8))
    print("T",n,TYPES.get(t,t),dims,"off",off)
