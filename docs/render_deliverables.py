"""Render preliminary competition PDFs from measured values; no invented results."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4, A0
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from xml.sax.saxutils import escape
import re

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'docs/deliverables'; OUT.mkdir(exist_ok=True)
PLOTS=ROOT/'results/preliminary/plots'
NAVY="#163e39"; GREEN="#087f5b"; MUTED="#59716a"; LIGHT="#e8f4ee"; DARK="#172d29"; GOLD="#b46324"
try:
    for name, file in [('Body','LiberationSerif-Regular.ttf'),('BodyBold','LiberationSerif-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(Path('/usr/share/fonts/truetype/liberation')/file)))
except Exception:
    pass
REG='Body' if 'Body' in pdfmetrics.getRegisteredFontNames() else 'Times-Roman'
BOLD='BodyBold' if 'BodyBold' in pdfmetrics.getRegisteredFontNames() else 'Times-Bold'

def para(c, text, x, top, width, size=12, leading=16, color=DARK, font=REG):
    p=Paragraph(text, ParagraphStyle('p',fontName=font,fontSize=size,leading=leading,textColor=HexColor(color),spaceAfter=0))
    _,h=p.wrap(width,5000); p.drawOn(c,x,top-h); return top-h
def rect(c,x,y,w,h,fill,stroke=None,r=0):
    c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor(stroke or fill))
    if r:c.roundRect(x,y,w,h,r,fill=1,stroke=bool(stroke))
    else:c.rect(x,y,w,h,fill=1,stroke=bool(stroke))
def text(c,s,x,y,size=12,font='Helvetica',color=DARK):
    c.setFont(font,size);c.setFillColor(HexColor(color));c.drawString(x,y,s)
def img(c,p,x,y,w,h):
    c.drawImage(str(p),x,y,width=w,height=h,preserveAspectRatio=True,anchor='c',mask='auto')

# Strict two pages, 12 pt serif. Liberation Serif is a metric-compatible substitute;
# the production environment does not have the proprietary Times New Roman font.
abstract=(ROOT/'docs/ABSTRACT_TEMPLATE.md').read_text()
sections=re.split(r'^## (.+)$',abstract,flags=re.M)
content={sections[i]:sections[i+1].strip() for i in range(1,len(sections),2)}
name=OUT/'AgroEdge_Abstract.pdf';c=canvas.Canvas(str(name),pagesize=A4,pageCompression=1)
W,H=A4
def abstract_page(n):
    text(c,'AGROEDGE  |  MOLDSEF  •  INFORMATION TECHNOLOGY',48,H-35,9,'Helvetica-Bold',MUTED)
    c.setStrokeColor(HexColor(GREEN));c.line(48,H-45,W-48,H-45)
    c.setFont('Helvetica',9);c.setFillColor(HexColor(MUTED));c.drawRightString(W-48,32,f'{n} / 2  |  Preliminary results')
    return H-65
y=abstract_page(1)
y=para(c,'AgroEdge: Offline AI-Assisted Crop-Leaf Screening and Scouting Planner',48,y,W-96,12,16,font=BOLD)-12
y=para(c,'Alexandru Arhirii  •  Orizont  •  Solo entry  •  23 December 2026<br/>Supervisor: Azamat Jauysh',48,y,W-96,12,16)-20
for title in ('Research problem and objective','Method','Results'):
    y=para(c,escape(title),48,y,W-96,12,16,font=BOLD)-5
    y=para(c,escape(content[title]),48,y,W-96,12,16)-15
assert y>49,y
c.showPage()
y=abstract_page(2)
for title in ('Practical and economic applicability','Limitations and conclusion'):
    value=content[title].split('\n\nSources:')[0]
    y=para(c,escape(title),48,y,W-96,12,16,font=BOLD)-5
    y=para(c,escape(value),48,y,W-96,12,16)-15
y=para(c,'Selected references',48,y,W-96,12,16,font=BOLD)-5
for ref in [
    'Mohanty, Hughes & Salathé (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7:1419. doi:10.3389/fpls.2016.01419.',
    'CCAR (2025). Riscuri fitosanitare în 2025. ccar.gov.md.',
    'Government of Moldova, Decision 771/2025, effective 1 January 2026; Darwin Moldova Intel Core i3 catalogue (accessed 23 December 2026).',
    'Complete results, cost evidence and AI disclosure: github.com/alexandru222008-ai/aquaguards (docs/ and results/preliminary/).'
]:
    y=para(c,escape(ref),48,y,W-96,12,16)-7
assert y>49,y
c.save()

# 1-page visual annex.
c=canvas.Canvas(str(OUT/'AgroEdge_Visual_Annex.pdf'),pagesize=A4,pageCompression=1)
rect(c,0,H-77,W,77,NAVY)
text(c,'AGROEDGE',34,H-40,24,'Helvetica-Bold','#ffffff')
text(c,'Visual annex | 23 December 2026 • Supervisor: Azamat Jauysh',34,H-59,10,'Helvetica','#ffffff')
text(c,'Three model comparison',34,H-99,14,'Helvetica-Bold')
img(c,PLOTS/'model_tradeoffs.png',28,H-262,W-56,155)
text(c,'Training and validation loss (3 epochs)',34,H-285,14,'Helvetica-Bold')
img(c,PLOTS/'loss_curves.png',28,H-437,W-56,145)
text(c,'MobileNetV3-Small: held-out confusion matrix',34,H-460,14,'Helvetica-Bold')
img(c,PLOTS/'mobilenet_v3_small_confusion.png',20,100,329,265)
y=H-490
y=para(c,'<b>90.63% accuracy</b><br/>0.9026 macro-F1<br/>95% image-level CI:<br/>0.8760–0.9231',360,y,198,13,17,font='Helvetica')-14
y=para(c,'<b>−29.60% state size</b><br/>Dynamic Linear-only INT8; no macro-F1 drop.',360,y,198,12,16,font='Helvetica')-13
y=para(c,'Latency used only 30 images. Static INT8 and full-data training remain unexecuted. Class ID key is in results/preliminary/plots.',360,y,198,10,14,font='Helvetica')
rect(c,34,35,W-68,52,LIGHT)
para(c,'Moldova scenario (not measured savings): 10 ha, 650 MDL/ha general spraying proxy, 15% hypothetical reduction and 8 h at 37.28 MDL/h = 676.76 MDL operating difference. Sources: CCAR (2025); Decision 771/2025; repo ROI_METHOD.md.',44,77,W-88,10,13,font='Helvetica')
c.save()

# A0 poster, portrait. Use a 3-column scientific poster at exact A0 dimensions.
c=canvas.Canvas(str(OUT/'AgroEdge_Poster_A0.pdf'),pagesize=A0,pageCompression=1)
W,H=A0; margin=100; gutter=55; cw=(W-2*margin-2*gutter)/3
rect(c,0,0,W,H,'#f3f7f4')
rect(c,0,H-485,W,485,NAVY)
text(c,'AGROEDGE',margin,H-150,112,'Helvetica-Bold','#ffffff')
para(c,'Offline AI-assisted crop-leaf screening and scouting',margin,H-195,W-2*margin,56,65,'#ffffff','Helvetica-Bold')
text(c,'Alexandru Arhirii  |  Orizont  |  Solo entry  |  Supervisor: Azamat Jauysh',margin,H-352,33,'Helvetica','#e4f4ea')
text(c,'Preliminary measured results · 23 December 2026',margin,H-416,29,'Helvetica','#b5dec8')
# Metric cards
card_top=H-550; card_h=245
for i,(large,small,sub) in enumerate([('90.63%','Test accuracy','MobileNetV3-Small'),('0.9026','Macro-F1','95% CI: 0.8760–0.9231'),('−29.60%','Serialized state size','Dynamic INT8; unchanged macro-F1')]):
    x=margin+i*(cw+gutter);rect(c,x,card_top-card_h,cw,card_h,'#ffffff',r=25)
    text(c,large,x+34,card_top-102,75,'Helvetica-Bold',GREEN)
    text(c,small,x+34,card_top-158,33,'Helvetica-Bold')
    para(c,escape(sub),x+34,card_top-180,cw-68,25,31,MUTED,'Helvetica')
y0=card_top-card_h-75
def panel(col, top, title, height):
    x=margin+col*(cw+gutter);rect(c,x,top-height,cw,height,'#ffffff',r=21)
    text(c,title,x+33,top-56,35,'Helvetica-Bold',GREEN)
    return x+33, top-85, cw-66
x,y,w=panel(0,y0,'01  •  Question & method',890)
for t in [
    '<b>Problem.</b> Farmers may need to inspect many leaves where internet connectivity is limited.',
    '<b>Research question.</b> Which compact CNN produces the best measured accuracy, size and CPU-latency trade-off? Can static INT8 preserve F1?',
    '<b>PlantVillage RGB</b> — 38 classes, seed 42. Group-separated split: 1,824 train / 456 validation / 608 test.',
    '<b>Experiment.</b> ImageNet-pretrained MobileNetV3-Small, ResNet18, EfficientNet-B0. Frozen backbones, 3 epochs, Tesla T4. Select checkpoints using validation loss.',
    '<b>Evaluation.</b> Held-out macro-F1, accuracy, CPU median and serialized state size. Dynamic quantization applies to Linear layers only.'
]:
    y=para(c,t,x,y,w,28,37,DARK,'Helvetica')-26
x,y,w=panel(0,y0-930,'02  •  Prototype workflow',755)
for title,body in [('1. Capture or select','Camera, image upload or attributed demo leaf.'),('2. Local model inference','Select an installed checkpoint and display top scores.'),('3. Human verification','Record observations by plot; export a scouting CSV.'),('4. Economic scenario','Calculate hypothetical operating differences and device recovery.')]:
    y=para(c,'<b>'+title+'</b><br/>'+body,x,y,w,28,38,DARK,'Helvetica')-28
y=para(c,'Not a diagnosis. No pesticide or dosage recommendations.',x,y,w,27,36,GOLD,'Helvetica-Bold')
x,y,w=panel(1,y0,'03  •  Measured comparison',890)
for title,sub in [('MobileNetV3-Small','90.625% accuracy | 0.9026 F1 | 9.295 ms'),('ResNet18','86.349% accuracy | 0.8587 F1 | 74.907 ms'),('EfficientNet-B0','89.967% accuracy | 0.8990 F1 | 34.524 ms')]:
    y=para(c,'<b>'+title+'</b><br/>'+sub,x,y,w,27,35,DARK,'Helvetica')-22
img(c,PLOTS/'model_tradeoffs.png',x,y-275,w,270);y-=300
para(c,'30 real test images, one CPU thread, preprocessing excluded. Static INT8 was not executed. No reliable MobileNet latency improvement established.',x,y,w,25,33,MUTED,'Helvetica')
x,y,w=panel(1,y0-930,'04  •  Failure cases',755)
img(c,PLOTS/'mobilenet_v3_small_confusion.png',x,y-470,w,460);y-=480
para(c,'Tomato target spot and early blight each had 43.75% recall (7/16). Full-data target remains unmet. Class ID key and all model plots are in the repository.',x,y,w,27,36,DARK,'Helvetica')
x,y,w=panel(2,y0,'05  •  Moldova economics',890)
for t in [
    '<b>Published proxies:</b> 500–800 MDL/ha general spraying estimate (CCAR, 2025); 37.28 MDL/h minimum wage (Government Decision 771/2025).',
    '<b>Example only:</b> 10 ha × 650 MDL/ha = 6,500 MDL baseline. Hypothetical 15% reduction = 975 MDL gross difference.',
    '8 h of additional scouting × 37.28 = 298.24 MDL.',
    '<b>Operating difference: 676.76 MDL.</b> New-laptop price proxy: 7,990 MDL. Break-even: 12 identical operations. At no reduction: −298.24 MDL.',
    '<b>Alternatives:</b> Plantix free farmer app; OneSoil free basic / paid advanced monitoring. AgroEdge distinguishes itself by local execution and reproducible research.',
    'No orchard invoice, field savings or safe reduction established. See full sensitivity and sources in ROI_METHOD.md.'
]:
    y=para(c,t,x,y,w,27,35,DARK,'Helvetica')-20
x,y,w=panel(2,y0-930,'06  •  Interpretation',755)
for t in [
    '<b>H2:</b> MobileNet gave the strongest preliminary comparison. Image-level confidence intervals were calculated from stored confusion counts.',
    '<b>H1:</b> static INT8 QDQ is not yet evaluated. Full-data fine-tuning, ≥120 timings with p95, and local independent data remain necessary.',
    'Bootstrap intervals are not group-aware. Controlled images are not equivalent to Moldovan orchard conditions. Structured pruning is outside this experiment.',
    'ChatGPT assisted implementation, analysis and documentation. Student must verify and defend results.'
]:
    y=para(c,t,x,y,w,27,36,DARK,'Helvetica')-25
# Wide footer row: chart plus evidence
bottom_y=120; end_top=y0-1715
rect(c,margin,bottom_y,W-2*margin,end_top-bottom_y,'#ffffff',r=20)
text(c,'07  •  Training evidence & reproducibility',margin+34,end_top-57,35,'Helvetica-Bold',GREEN)
img(c,PLOTS/'loss_curves.png',margin+35,bottom_y+86,(W-2*margin)*.62,end_top-bottom_y-160)
xx=margin+(W-2*margin)*.65
para(c,'<b>Sources and raw results</b><br/>Mohanty et al. (2016), PlantVillage; CCAR (2025), MAIA (2026), Decision 771/2025; Darwin catalogue; NBM. Full sources, confidence intervals, raw comparison and code:',xx,end_top-103,W-margin-xx-35,27,37,DARK,'Helvetica')
para(c,'github.com/alexandru222008-ai/aquaguards',xx,bottom_y+123,W-margin-xx-35,27,35,GREEN,'Helvetica-Bold')
text(c,'Research prototype • No independent field validation or measured agricultural savings',margin,52,26,'Helvetica-Bold',MUTED)
c.save()
