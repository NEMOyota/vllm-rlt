"""Render comparisons on the same pair of devices. Takes actual, unrounded median inputs."""
import csv,sys,math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(sz,b):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',sz,index=2)
def render(data,output):
    info={(r['base']+r['after'],r['work'],r['metric']):r for r in csv.DictReader(open(data/'directions.csv'))}
    jobs=[('C1','单请求 128 / 128','otqp'),('p128','128 / 8','t'),('p512','512 / 8','t'),('p2048','2048 / 8','t'),
          ('m1-511','1 + 1  ·  511','f'),('m1-512','1 + 1  ·  512','f'),('m7-512','7 + 1  ·  512','f'),('m1-2048','1 + 1  ·  2048','f'),
          ('d8','突发 C8  ·  32 / 48','ot'),('Mixed-C8','混合 C8','otpi'),('Variable-C8','变长 C8','otpi'),('Dynamic-C128','动态 C128','otpi')]
    desc={'o':('output_tps','吞吐 tok/s'),'t':('ttft_p50_ms','TTFT P50'),'q':('ttft_p95_ms','TTFT P95'),
          'f':('follower_ttft_p50_ms','新请求 TTFT P50'),'p':('tpot_p95_ms','TPOT P95'),'i':('itl_p95_ms','ITL P95')}
    pairs=[('AC','C 对上游'),('BC','C 对仅变基版'),('CX','X 对 C'),('AX','X 对上游')]
    rows=[(k,name,m) for k,name,mm in jobs for m in mm if ('AC',k,desc[m][0]) in info]
    W,H=2228,441+len(rows)*56
    im=Image.new('RGB',(W,H),'white')
    d=ImageDraw.Draw(im)
    ink='#153343';muted='#48667B';teal='#007568';red='#ae371e';line='#D2E0E5'
    def txt(x,y,v,sz=23,col=ink,b=False,anchor='lm'):
        d.text((x,y),v,font=font(sz,b),fill=col,anchor=anchor)
    txt(56,45,'#292    /    H100 SXM × 2     ·     TP2     ·     Inkling-2 Mini VarLoop',26,teal,True)
    txt(W-60,45,'3,072 KV 块    /    同设备正序与反序',25,muted,False,'rm')
    txt(55,111,'逐 Pass 派发与跨 Pass 输入复用的实测差异',48,ink,True)
    txt(56,176,'C 为 11 项评审改动版，X 额外复用预填充和混排输入。每格分别比较两次独立启动，每次取 3 个窗口的中位数。',26,muted)
    txt(55,260,'请求负载',24,ink,True)
    txt(289,260,'指标',24,ink,True)
    x0=510; w=(W-560)/5
    for i,heading in enumerate(['上游实测']+[a[1] for a in pairs]):
        x=x0+w*(i+.5);txt(x,232,heading,25,ink,True,'mm')
        for h,sub in enumerate(['正序','反序']):txt(x+(-.25 if h==0 else .25)*w,271,sub,20,muted,False,'mm')
    for j,(k,title,m) in enumerate(rows):
        y=322+j*56
        if not j or k!=rows[j-1][0]:
            d.line((55,y-28,W-55,y-28),line,width=1)
            txt(54,y,title,22,ink,True)
        key,metric=desc[m];txt(289,y,metric,22,muted)
        q=info['AC',k,key]
        for i in (1,2):
            x=x0+w*(i*.5-.25)
            txt(x,y,f"{float(q['before'+str(i)]):,.2f}",22,ink,False,'mm')
        for u,(pair,label) in enumerate(pairs,1):
            a=info[pair,k,key]
            for i in (1,2):
                x=x0+w*(u+i*.5-.25)
                v=float(a['pct'+str(i)])
                val=v if m=='o' else -v
                fill='#f2f6f8';c=muted
                if abs(val)>=1:
                    vcol=(34,139,121) if val>0 else (196,66,32)
                    z=min(.32,.10+.12*math.log10(abs(val)))
                    fill=tuple(round(255*(1-z)+q*z) for q in vcol)
                    c=teal if val>0 else red
                delta=f'{v:+.1f}%' if abs(v)>=.05 else '0.0%'
                d.rounded_rectangle((x-w*.241,y-24,x+w*.241,y+24),5,fill)
                txt(x,y,delta,24,c,abs(val)>=1,'mm')
    y=H-106
    d.line((54,y-24,W-55,y-24),line,width=2)
    txt(54,y+5,'绿色为改善，红色为下降，绝对变化不足 1% 用灰色。吞吐越高越好，时延越低越好，时延单位为 ms。',23,muted)
    txt(54,y+50,'1 + 1 和 7 + 1 显示活跃 Decode 期间新到请求的首字。图中保留全部正式测量，FULL 未命中专项另表统计。',23,muted)
    im.save(output,optimize=True)
if __name__=='__main__':render(Path(sys.argv[1]),sys.argv[2])
