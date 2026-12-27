"""Present FULL inventory miss as a separate controlled experiment, by GPU type."""
from pathlib import Path
import sys
import csv
from PIL import Image,ImageDraw
from heat292 import font
from collect import save


def data(folder):
    with (folder/'directions.csv').open() as f:
        return {(r['base']+r['after'],r['work'],r['metric']):r for r in csv.DictReader(f)}


def export(root, gap_h100=None):
    rows = []
    for device, miss, regular in [
        ('3080',root/'3080'/'missnew'/'compare',root/'3080'/'main'/'compare'),
        ('H100',gap_h100 or root/'h100'/'readback'/'reports'/'gap-summary',root/'h100'/'readback'/'reports'/'main-summary')]:
        sparse = data(miss)
        normal = data(regular)
        for w in ('slice','d5','d8','d12','Mixed-C8'):
            for key in ('output_tps','ttft_p50_ms','ttft_p95_ms','tpot_p95_ms','itl_p95_ms','e2e_p95_ms'):
                r = sparse['CJ',w,key]
                for i in '12':
                    dense = normal.get(('AC',w,key))
                    full = float(dense['after'+i]) if dense else None
                    c, j = float(r['before'+i]), float(r['after'+i])
                    rows.append(dict(device=device, work=w, metric=key, order=i,
                                     C=c, J=j, ratio=j/c, pct=100*(j/c-1),
                                     JIT_pairs=r['jit_pairs'+i],C_regular=full,J_over_regular=j/full if full else None))
    out=root/'h100'
    save(out/'full-miss.csv',rows)
    img=Image.new('RGB',(2020,1440),'white')
    draw=ImageDraw.Draw(img)
    ink='#132E40';gray='#506878';teal='#006d62';warm='#ac3a20';bg='#f0f5f7'
    def text(x,y,s,size=24,color=ink,b=False,anchor='lm'):
        draw.text((x,y),s,font=font(size,b),fill=color,anchor=anchor)
    text(52,54,'#292     /     FULL 未命中专项     ·     TP2',29,teal,True)
    text(1960,54,'Inkling-2 Mini VarLoop    /    3,072 KV 块',25,gray,False,'rm')
    text(50,120,'FULL 只录到 4 行时，借用 PIECEWISE 能恢复多少吞吐？',48,ink,True)
    text(52,186,'C 超出范围走 eager。J 仅在选图前查找可用的共享 PIECEWISE 桶。灰色数值来自主矩阵的常规 FULL 配置，单列供参考。',26,gray)
    want=[('slice','C1 · 128/48'),('d5','C5 · 32/48'),('d8','C8 · 32/48'),('d12','C12 · 32/48'),('Mixed-C8','Mixed C8')]
    for ix,device in enumerate(['H100','3080']):
        left=50+ix*998
        text(left,269,('H100 SXM × 2' if device=='H100' else 'RTX 3080 × 2'),34,ink,True)
        text(left+942,271,'吞吐  tok/s',24,gray,False,'rm')
        for j,(x,heading) in enumerate([(0,'工况'),(258,'顺序'),(388,'C'),(555,'J'),(716,'J / C'),(888,'C 常规')]):
            text(left+x,340,heading,25,gray,False,'lm' if j==0 else 'mm')
        for k,(w,desc) in enumerate(want):
            y=385+k*138
            text(left,y+57,desc,25,ink,True)
            for order in ('1','2'):
                z=y+24+(int(order)-1)*62
                r=next(x for x in rows if x['device']==device and x['order']==order and x['work']==w and x['metric']=='output_tps')
                draw.rounded_rectangle((left+216,z-26,left+947,z+26),6,fill=bg)
                text(left+258,z,('正序' if order=='1' else '反序') if device=='H100' else ('L' if order=='1' else 'R'),22,gray,False,'mm')
                for x,h in ((388,'C'),(555,'J'),(888,'C_regular')):
                    val=r[h]
                    text(left+x,z,format(val,',.1f') if val else '·',27,gray if h=='C_regular' else ink,False,'mm')
                c=teal if r['ratio']>=1.01 else (warm if r['ratio']<.99 else gray)
                text(left+716,z,f"{r['ratio']:.2f}×",28,c,True,'mm')
    draw.line((52,1088,1968,1088),fill='#cadde4',width=2)
    for col,(title,body) in enumerate([
        ('同一份 32/48，按 C8 对照常规 FULL','J 的吞吐占常规 C 的比例'),
        ('混排首字仍受请求顺序影响','J 相对小桶 C 的 TTFT P50 变化')]):
        start=50+col*998
        text(start,1135,title,31,ink,True)
        text(start,1182,body,24,gray)
        for ix,dev in enumerate(['H100','3080']):
            text(start,1233+ix*49,'H100' if not ix else '3080',26,ink)
            vals=[x for x in rows if x['device']==dev and x['work']==('Mixed-C8' if col else 'd8')
                            and x['metric']==('ttft_p50_ms' if col else 'output_tps')]
            numbers=[f"{x['pct']:+.1f}%" if col else f"{x['J_over_regular']*100:.1f}%" for x in vals]
            text(start+154,1233+ix*49,'     /     '.join(numbers),29,teal if not col else ink,True)
    text(52,1365,'每格取同服务 3 个正式窗口中位数。H100 在同一对卡上反转启动顺序，3080 的 L、R 各用不同的两张卡，版本顺序相反。',24,gray)
    text(52,1407,'实际宽度随请求到达和退出变化。常规主测与小桶实验分开启动，跨矩阵比例只用于判断回退路径的性能上限。',23,gray)
    img.save(out/'full-miss.png',optimize=True)


if __name__=='__main__':
    export(Path(sys.argv[1]))

