import av, csv, glob, os, re, numpy as np, statistics as st, collections
D="continuous_eval_data/raw_rounds/hl"; META="rev3_clean_rerun_and_control/protocol/hl_recording_metadata.csv"
rows={r["id"]:r for r in csv.DictReader(open(META,encoding="utf-8"))}
files=sorted(glob.glob(D+"/*.mp4"))
info=[]
for f in files:
    idd=os.path.basename(f)[:-4]
    c=av.open(f); v=c.streams.video[0]; cc=v.codec_context
    meta=dict(codec=cc.name,prof=cc.profile,pix=cc.pix_fmt,w=cc.width,h=cc.height,rate=str(v.average_rate),crange=str(cc.color_range),
              cspace=str(cc.colorspace), audio=(c.streams.audio[0].codec_context.name,c.streams.audio[0].codec_context.sample_rate) if c.streams.audio else None)
    pts=[];key=[]
    for pkt in c.demux(v):
        if pkt.pts is None: continue
        pts.append(int(pkt.pts)); key.append(bool(pkt.is_keyframe))
    c.close()
    c=av.open(f); means=[]
    for fr in c.decode(video=0): means.append(float(fr.to_ndarray(format="gray").mean()))
    c.close()
    n=len(means); d=np.diff(sorted(pts)); kidx=[i for i,k in enumerate(key) if k]
    mm=re.search(r"(\d+)f\)",rows[idd]["notes"]); expf=int(mm.group(1)) if mm else None
    meta.update(id=idd,n=n,expf=expf,cfr=len(set(d.tolist()))==1,gop=int(np.diff(kidx).max()) if len(kidx)>1 else None,
                br=os.path.getsize(f)*8/(n/30)/1e6, first=min(means[:3]), last=min(means[-3:]), minmean=min(means), argmin=int(np.argmin(means)))
    info.append(meta)
for k in ("codec","prof","pix","w","h","rate","cfr","crange","cspace","audio"):
    print(k,dict(collections.Counter(str(i[k]) for i in info)))
print("frames==meta",sum(i["n"]==i["expf"] for i in info),"/",len(info),[(i["id"],i["n"],i["expf"]) for i in info if i["n"]!=i["expf"]][:8])
print("gop",dict(collections.Counter(str(i["gop"]) for i in info)))
brs=[i["br"] for i in info]; print("bitrate Mbps median %.2f min %.2f max %.2f"%(st.median(brs),min(brs),max(brs)))
ns=[i["n"] for i in info]; print("frames median %d min %d max %d"%(st.median(ns),min(ns),max(ns)))
dark=[(i["id"],round(i["first"],1),round(i["last"],1)) for i in info if i["first"]<20 or i["last"]<20]
print("dark first/last (<20):",len(dark),dark[:20])
print("dark anywhere (<10):",[(i["id"],i["argmin"],i["n"],round(i["minmean"],1)) for i in info if i["minmean"]<10][:20])
