"""Draw paired, aligned ops-only timelines from analyze.py tables."""
import csv, gzip, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.collections import PolyCollection

BASE='#18344a'
SUB='#46667b'
FG='#147467'
ORANGE='#ba531a'
LEAD='#24569e'
LIGHT='#e5edf0'
GREEN='#008071'
PALE='#f3f7fa'
GOLD='#a47112'
ACC='#8352a6'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':BASE,'axes.labelcolor':SUB,'xtick.color':SUB,'ytick.color':BASE,'axes.edgecolor':LIGHT,'pdf.fonttype':42})
data=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)

def rows(form,work):
    with (data/(form+'.csv')).open() as f:return [d for d in csv.DictReader(f) if d['work']==work]

def load(work,arm):
    with gzip.open(data/(work+'-'+arm+'.json.gz'),'rb') as f:return json.load(f)

def sfx(s):return 'W1   ·   128 in / 128 out' if s=='W1' else 'W3   ·   4,096 in / 128 out'

def draw(work,zoom):
    rec=[load(work,k) for k in ('F','G2')]
    boundary=rows('boundary',work)
    fig=plt.figure(figsize=(16,10),facecolor='white')
    axes=[fig.add_axes([.148,bt,.817,.27]) for bt in [.554,.177]]
    t=fig.text
    t(.035,.959,'PR4    /    INKLING-2 MINI VARLOOP     •     '+sfx(work)+'     •     C1',fontsize=12,color=FG,weight='bold')
    t(.965,.959,'H100 SXM × 2    /    TP2    /    BF16    /    Ops-only',fontsize=11,ha='right',color=SUB)
    t(.035,.907,'First Decode submission and the sampling receipt' if zoom else 'One request from client send to stream completion',weight='bold',fontsize=23)
    t(.035,.869,('Zero marks scheduler consumption of the last Prefill sampling result. Negative times precede that event.' if zoom else 'Both panels align at client send. The vertical line marks the first sampling result consumed by the scheduler.'),fontsize=12,color=SUB)
    def reference(r):return r['window']['receipt_us'] if zoom else r['window']['request_start_us']
    if zoom:
        a=min(min(r['window']['mp_prefill_coda_us'],r['window']['mp_prelude_us'])-reference(r) for r in rec)
        b=max(max(float(x['core_kernel_us']) for x in boundary if x['arm']==r['window']['arm'])-reference(r) for r in rec)
        span=max(1000,b-a)
        lim=((a-.04*span)/1000,(b+.055*span)/1000)
    else:
        lim=(0,max(r['window']['request_end_us']-reference(r) for r in rec)*.001012)
    for panel,(r,ax) in enumerate(zip(rec,axes)):
        w=r['window']
        origin=reference(r)
        f=r['first']; arm=w['arm']
        stamps=r['stamps']
        def x(u):return (u-origin)/1000
        def drawbars(spans,track,color,height=.52,alpha=1.):
            pts=[]
            for start,stop,*_ in spans:
                l,rgt=x(start),x(stop)
                if rgt<lim[0] or l>lim[1]: continue
                y=track-height/2
                pts.append([(l,y),(l,y+height),(rgt,y+height),(rgt,y)])
            if pts:
                ax.add_collection(PolyCollection(pts,facecolor=color,edgecolor='none',alpha=alpha,rasterized=True))
        yy=.84-panel*.377
        t(.035,yy,'F    /    #257 + #292 + #293' if not panel else 'G2   /   F + running-first + first Decode lookahead',fontsize=13,weight='bold')
        if zoom:
            summary=f"Prelude RPC {w['prelude_minus_receipt_us']/1000:+.3f} ms      Core 0 RPC {x(w['mp_core0_us']):+.3f} ms"
        else:
            summary=f"Receipt {x(w['receipt_us']):.2f} ms      Client end {x(w['request_end_us']):.2f} ms     ·     profiled"
        t(.965,yy,summary,fontsize=11,ha='right',color=SUB)
        ax.set_xlim(*lim)
        ax.set_ylim(-1.96 if zoom else -.61,9.65)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.7,color=LIGHT,zorder=-3)
        for yi in range(10):
            if yi%2: ax.axhspan(yi-.44,yi+.44,color=PALE,zorder=-6,lw=0)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_yticks(range(9,-1,-1),['Scheduler','MP submission','Rank 0   Worker','Graph launch','Host sync','GPU kernels' if zoom else 'GPU activity','Rank 1   Worker','Graph launch','Host sync','GPU kernels' if zoom else 'GPU activity'])
        ax.tick_params(axis='y',length=0,pad=12,labelsize=10)
        ax.tick_params(axis='x',labelsize=10,length=3)
        ax.axvline(x(w['receipt_us']),color=ORANGE,lw=1.35,zorder=6)
        if not zoom:
            ax.axvline(x(w['request_end_us']),color=SUB,lw=1,linestyle=':')
            ax.axvspan(x(w['request_end_us']),lim[1],color='#f3f3f3',lw=0)
        for y,kind in [(9,'schedule'),(8,'mp_submit')]:
            drawbars(stamps[kind][:f],y,LEAD)
            drawbars(stamps[kind][f:],y,FG)
        drawbars(stamps['consume'],9,ORANGE,.29)
        for ri,g in enumerate(r['ranks']):
            yy=7-4*ri
            drawbars(g['workers'][:f],yy,LEAD)
            drawbars(g['workers'][f:],yy,FG)
            drawbars(g['graphs'],yy-1,ACC)
            drawbars(g['sync'],yy-2,GOLD)
            if zoom:
                drawbars([(a,b) for a,b,i in g['local_kernels'] if i<f],yy-3,LEAD,.68)
                drawbars([(a,b) for a,b,i in g['local_kernels'] if i>=f],yy-3,FG,.68)
                drawbars(g['copies'],yy-3,'#99acb7',.34)
            else:
                v=np.asarray(g['busy_us_per_250'])/250
                ax.imshow(v[None,:],extent=(0,len(v)*.25,yy-3.31,yy-2.69),cmap=mpl.colors.LinearSegmentedColormap.from_list('act',['#f4f7f8',GREEN]),vmin=0,vmax=1,aspect='auto',interpolation='bilinear',rasterized=True)
        if zoom:
            xs=[x(w[k]) for k in ['mp_prelude_us','mp_core0_us']]
            for i,xx in enumerate(xs):
                ax.scatter([xx],[8],s=46,color=FG if not i else '#152e46',zorder=10,edgecolor='white',lw=.9)
                ax.annotate('Prelude' if not i else 'Core 0',xy=(xx,8),xytext=((-8 if not i else 8),6),textcoords='offset points',
                            ha='right' if not i else 'left',va='bottom',color=FG if not i else BASE,weight='bold',fontsize=9.5,
                            bbox=dict(boxstyle='round,pad=.15',facecolor='white',alpha=.92,edgecolor='none'),zorder=10)
            # Mark the entire transition rather than the residual gap before Prelude.
            rankrow=next(it for it in boundary if it["arm"]==arm and it["rank"]=="0")
            lo,hi=[x(float(rankrow[k])) for k in ("prefill_last_kernel_end_us","core_kernel_us")]
            for pos in (lo,hi):ax.vlines(pos,-.94,3.91,lw=.86,linestyle="dotted",color=BASE,alpha=.84,zorder=9)
            ax.annotate("", xy=(hi,-.85), xytext=(lo,-.85),
                        arrowprops=dict(arrowstyle="<->",lw=1.25,color=BASE,shrinkA=0,shrinkB=0))
            mid=(hi+lo)/2
            dx=lim[1]-lim[0]
            ax.text(np.clip(mid,lim[0]+dx*.19,lim[1]-dx*.19),-1.46,
                f"Rank 0    Coda end to Core 0    {hi-lo:.3f} ms",
                ha="center",va="center",fontsize=9.5,weight="bold",color=BASE,zorder=11,bbox=dict(facecolor="white",edgecolor="none",pad=.5))
        else:
            ax.annotate('First sampling receipt',xy=(x(w['receipt_us']),9.34),xytext=(9,0),
                        textcoords='offset points',ha='left',va='top',fontsize=9,color=ORANGE,
                        bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1.3))
        ax.set_xlim(*lim)
    t(.966,.129,'Time from '+('receipt' if zoom else 'send')+' (ms)',ha='right',fontsize=10.5,color=SUB)
    for xx,name,col in [(.035,'Prefill',LEAD),(.134,'Decode',FG),(.241,'Receipt handling',ORANGE),(.412,'CUDA Graph launch',ACC),(.594,'Host synchronize calls',GOLD),(.811,'Copy / memset' if zoom else 'End of request',SUB)]:
        t(xx,.091,'■',fontsize=13,color=col)
        t(xx+.016,.091,name,fontsize=10.5)
    t(.035,.052,'GPU rows show the worker compute stream. The arrow includes work and waits, from the last Prefill Coda kernel end to the first Core 0 kernel.' if zoom else 'GPU rows show recorded kernel, copy and memset coverage per 250 µs bin. Dense intervals can merge at this scale. See the separate handoff view.',color=SUB,fontsize=10.4)
    t(.035,.025,'One warm capture per panel. Profiling affects timing. Use unprofiled benchmark windows for throughput and latency comparisons.',color=SUB,fontsize=10.4)
    fig.savefig(out/(work+('-handoff' if zoom else '-request')+'.png'),dpi=158)
    fig.savefig(out/(work+('-handoff' if zoom else '-request')+'.pdf'),dpi=220)
    plt.close(fig)

for w in ('W1','W3'):
    if (data/(w+'-F.json.gz')).exists():
        for z in [True,False]:draw(w,z)

def summary_plot():
    fig=plt.figure(figsize=(15.5,9.6),facecolor='white')
    t=fig.text
    t(.045,.944,'PR4    /    INKLING-2 MINI VARLOOP     •     SINGLE-REQUEST CHECK',fontsize=12,color=FG,weight='bold')
    t(.955,.944,'H100 SXM × 2    /    TP2    /    BF16    /    Unprofiled',ha='right',fontsize=11,color=SUB)
    t(.045,.884,'What changes between the first two streamed tokens?',fontsize=24,weight='bold')
    t(.045,.838,'F combines #257, #292 and #293. G2 adds Inkling running-first scheduling and the first Decode lookahead.',fontsize=12,color=SUB)
    for col,work in enumerate(['W1','W3']):
        l=.045+col*.485
        t(l,.774,sfx(work),fontsize=16,weight='bold')
        cl=rows('client',work)
        use={(x['rep'],x['idx']) for x in cl if x['arm']=='F' and x['split_ok']=='True'} & {(x['rep'],x['idx']) for x in cl if x['arm']=='G2' and x['split_ok']=='True'}
        comp=rows('components',work)
        ax=fig.add_axes([l+.035,.528,.355,.19])
        a=[[float(x['first_gap_ms']) for x in cl if x['arm']==label and (x['rep'],x['idx']) in use] for label in ('F','G2')]
        for y,vs,name,color in [(1,a[0],'F',LEAD),(0,a[1],'G2',FG)]:
            p50,p95=np.percentile(vs,[50,95])
            ax.axhline(y,color=LIGHT,lw=.9)
            ax.scatter(vs,y+np.linspace(-.19,.19,len(vs)),color=color,marker='o',s=19,alpha=.42,zorder=4,lw=0)
            ax.scatter([p50],[y],s=94,color=color,edgecolor='white',lw=1.4,zorder=7)
            ax.text(.985,y+.32,f'{p50:.2f} ms median',fontweight='bold',color=color,transform=ax.get_yaxis_transform(),ha='right',fontsize=11.5)
        ax.set_xlim(0, max(12,max(a[0]+a[1])*1.08))
        ax.set_ylim(-.45,1.58)
        ax.set_yticks([0,1],['G2','F'])
        ax.xaxis.grid(True,color=LIGHT,lw=.75)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(axis='y',length=0,labelsize=12,pad=10)
        ax.tick_params(axis='x',length=0,pad=6)
        t(l,.458,f'First delivery gap in ms    /    {len(use)} of 24 matched request pairs',color=SUB,fontsize=10.7)
        m=rows('medians',work)
        get=lambda items,k,arm:float(next(r[k] for r in items if r['arm']==arm))
        for i,(name,key,src) in enumerate([('Output tok/s','output_throughput',m),('TTFT P50 (ms)','ttft50',m),('TTFT P95 (ms)','ttft95',m),('TPOT P95 (ms)','tpot95',m),('ITL P95 (ms)','itl95',m),('E2E P95 (ms)','e2el95',m)]):
            y=.362-i*.040
            if i==0:
                for j,xx in enumerate([.0,.227,.308,.404]):
                    t(l+xx,y+.041,['Window medians','F','G2','G2 vs F'][j],color=SUB,fontsize=10,ha='right' if j else 'left',weight='bold')
            f=get(src,key,'F'); g=get(src,key,'G2'); delta=100*(g/f-1)
            fig.add_artist(plt.Rectangle((l-.005,y-.0125),.413,.036,transform=fig.transFigure,color=PALE if i%2==0 else 'white',zorder=-2))
            t(l,y,name,fontsize=11)
            for val,x0 in [(f,.227),(g,.308)]:t(l+x0,y,format(val,'.3f' if val<10 else '.2f'),ha='right',fontsize=11)
            t(l+.404,y,f'{delta:+.2f}%',color=FG if delta*(1 if i==0 else -1)>0 else ORANGE,ha='right',fontsize=11,weight='bold')
    t(.045,.093,'Top panels show client intervals for matched requests with 127 recorded intervals. Small dots are individual observations. Large dots mark medians.',fontsize=10.5,color=SUB)
    t(.045,.061,'Tables use all requests and the median of three windows of eight requests each. Deltas use G2 / F − 1. Lower latency is better.',color=SUB,fontsize=10.5)
    t(.045,.029,'One service start per arm, F followed by G2. Client intervals include streaming and buffering. These are separate from the profiling runs.',color=SUB,fontsize=10.5)
    fig.savefig(out/'client.png',dpi=155)
    fig.savefig(out/'client.pdf',dpi=220)
    plt.close(fig)

if (data/'components.csv').exists():summary_plot()
