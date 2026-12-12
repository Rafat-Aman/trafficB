"""Charts from measured results only. Run with the project venv python. Reads the git-ignored corridor build."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
M="/home/rafat/Storage/STUDY/spring26/spring26/499B/AI-Traffic-Surveillance-System-for-Dhaka-City/dataset11december/corridor"
G="#2f5f9e"; B="#007a63"; GR="#878887"; INK="#181818"; SEC="#444444"; BG="#ffffff"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,"axes.labelcolor":SEC,"xtick.color":SEC,"ytick.color":SEC,
 "axes.edgecolor":"#878887","axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":BG,"axes.facecolor":BG,"axes.grid":True,"grid.color":"#e3e3e3","axes.axisbelow":True})
def save(fig,name):
    for e,kw in (("svg",{}),("pdf",{}),("png",{"dpi":300})): fig.savefig(f"{name}.{e}",bbox_inches="tight",**kw)
    plt.close(fig)
pairs=["Kuril to\nShewra","Shewra to\nKurmitola","Kuril to Kurmitola\n(end to end)"]
# 1 re-ID precision/recall (pooled, final build)
P=[(139,169),(331,371),(150,204)]; R=[(139,152),(331,369),(150,193)]
fig,ax=plt.subplots(figsize=(7.5,4)); w=0.36
for i,(a,b) in enumerate(zip(P,R)):
    for off,(k,n),c,l in ((-w/2,a,G,"Precision"),(w/2,b,B,"Recall")):
        ax.bar(i+off,k/n,w*0.95,color=c,label=l if i==0 else None)
        ax.text(i+off,k/n+0.015,f"{k/n:.2f}\n{k}/{n}",ha="center",va="bottom",fontsize=9,color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(pairs); ax.set_ylim(0,1.15); ax.set_ylabel("share"); ax.legend(frameon=False,loc="upper right",ncol=2)
ax.set_title("Re-ID against number-plate truth (2-fold, pooled)",loc="left",fontsize=12,fontweight="bold"); ax.grid(axis="x",visible=False)
save(fig,"reid_precision_recall")
# 2 coverage
fig,ax=plt.subplots(figsize=(6,3.4)); v=[1079,978,752]
ax.barh(["Seen by 1 camera","Seen by 2 cameras","Seen by 3 cameras"][::-1],v[::-1],color=G,height=0.5)
for y,x in enumerate(v[::-1]): ax.text(x+15,y,f"{x:,}",va="center")
ax.set_xlim(0,1250); ax.set_xlabel("vehicles (total 2,809)"); ax.grid(axis="y",visible=False)
ax.set_title("Vehicles by number of cameras that saw them",loc="left",fontsize=12,fontweight="bold"); save(fig,"coverage_by_cameras")
# 3 journey times
s=json.load(open(f"{M}/view/stats.json"))["journeys"]
fig,axs=plt.subplots(1,3,figsize=(11,3.4),sharey=False)
for ax,(k,t) in zip(axs,zip(["kuril->shewra","shewra->kurmitola","kuril->kurmitola"],["Kuril to Shewra\n(about 550 m)","Shewra to Kurmitola\n(about 370 m)","Kuril to Kurmitola\n(Shewra missed them)"])):
    d=s[k]; tr=[x[0] for x in d["samples"]]
    hi=min(max(tr),200); ax.hist([x for x in tr if x<=hi],bins=30,range=(0,hi),color=G,edgecolor="white",linewidth=0.6)
    ax.axvline(d["travel_s"]["median"],color=INK,lw=1.2); ax.text(d["travel_s"]["median"]+2,ax.get_ylim()[1]*0.9,f"median {d['travel_s']['median']:.0f} s",fontsize=9)
    ax.set_title(f"{t}\nn = {d['n']:,} (plotted {len(tr):,})",fontsize=10,loc="left"); ax.set_xlabel("travel time (s)")
axs[0].set_ylabel("vehicles"); fig.suptitle("Journey time between footbridges",x=0.01,ha="left",fontweight="bold",fontsize=12)
fig.tight_layout(); save(fig,"journey_times")
# 4 model comparison
fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
data={"Precision":([0.765,0.891,0.719],[0.827,0.892,0.741]),"Recall":([0.836,0.889,0.741],[0.914,0.897,0.788])}
for ax,(nm,(tm,vw)) in zip(axs,data.items()):
    for i in range(3):
        ax.bar(i-0.19,tm[i],0.36,color=GR,label="Team model" if i==0 else None); ax.bar(i+0.19,vw[i],0.36,color=G,label="VeRi-Wild model" if i==0 else None)
        ax.text(i-0.19,tm[i]+0.01,f"{tm[i]:.2f}",ha="center",fontsize=9); ax.text(i+0.19,vw[i]+0.01,f"{vw[i]:.2f}",ha="center",fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Kuril to\nShewra","Shewra to\nKurmitola","Kuril to\nKurmitola"],fontsize=9); ax.set_ylim(0,1.1); ax.set_title(nm,loc="left",fontsize=11); ax.grid(axis="x",visible=False)
axs[0].legend(frameon=False,loc="lower left"); fig.suptitle("Why VeRi-Wild was chosen (plate truth, 2-fold)",x=0.01,ha="left",fontweight="bold",fontsize=12)
fig.tight_layout(); save(fig,"reid_model_comparison")
# 5 OCR v4
fig,ax=plt.subplots(figsize=(6,3)); lab=["Right number","Wrong number","No reading"]; val=[85.9,11.5,2.5]
ax.barh(lab[::-1],val[::-1],color=[GR,"#c2551c",G],height=0.5)
for y,x in enumerate(val[::-1]): ax.text(x+1.5,y,f"{x}%",va="center")
ax.set_xlim(0,100); ax.set_xlabel("share of 355 readable test-road plates"); ax.grid(axis="y",visible=False)
ax.set_title("Plate reader v4, blind test road",loc="left",fontsize=12,fontweight="bold"); save(fig,"ocr_v4_test")
# 6 plates read by frame rate
fig,ax=plt.subplots(figsize=(5.5,3.2)); v=[78,18]; ax.bar(["120 fps video\n(169 of 216)","three 8K 30 fps videos\n(45 of 246)"],v,color=[G,GR],width=0.45)
for x,y in enumerate(v): ax.text(x,y+2,f"{y}%",ha="center")
ax.set_ylim(0,100); ax.set_ylabel("plates read, of those 80 px or wider"); ax.grid(axis="x",visible=False)
ax.set_title("Motion blur costs plate reads",loc="left",fontsize=12,fontweight="bold"); save(fig,"plates_read_by_fps")
# 7 signal control (synthetic)
fig,ax=plt.subplots(figsize=(6.5,3.2)); n=["Fixed, equal","Fixed, tuned","Max pressure"]; v=[183.5,135.4,71.0]
ax.barh(n[::-1],v[::-1],color=[G,GR,GR],height=0.5)
for y,x in enumerate(v[::-1]): ax.text(x+3,y,f"{x} s",va="center")
ax.set_xlim(0,220); ax.set_xlabel("mean delay (s), load 0.8"); ax.grid(axis="y",visible=False)
ax.set_title("Signal control: SIMULATED 3x3 grid, not Dhaka data",loc="left",fontsize=12,fontweight="bold"); save(fig,"signal_control_synthetic")
