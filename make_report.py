from pathlib import Path
import csv, json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parent
RES = ROOT/'results'
W,H=A4
L,R = 43, W-43
PAPER='#faf8f1'
INK='#181a1b'
RED='#dc3c20'
GRAY='#535452'
LIGHT='#a2a29b'
RULE='#cac9c1'
ACCENT='#ff5233'
FONTDIR=Path('/System/Library/Fonts/Supplemental')

def font(name,file,fallback):
    path=FONTDIR/(file+'.ttf')
    if not path.is_file():
        return fallback
    pdfmetrics.registerFont(TTFont(name,str(path)))
    return name

S=font('Sans','Arial','Helvetica')
B=font('Strong','Arial Bold','Helvetica-Bold')
T=font('Text','Georgia','Times-Roman')
I=font('Italic','Georgia Italic','Times-Italic')
M=font('Mono','Courier New Bold','Courier-Bold')
def read(name):
    with open(RES/name,encoding="utf-8") as f:
        return list(csv.DictReader(f))

def width(t,face,size,tracking=0):
    return pdfmetrics.stringWidth(t,face,size)+max(0,len(t)-1)*tracking

def text(x,y,t,size=11,face=S,colour=INK,align='left',tracking=0):
    w=width(t,face,size,tracking)
    if align=='right': x-=w
    elif align=='center': x-=w/2
    if x < L-2 or x+w>R+2: print('Check horizontal margin',round(x),round(x+w),t[:35])
    q=c.beginText(x,H-y)
    q.setFont(face,size)
    q.setCharSpace(tracking)
    q.setFillColor(HexColor(colour))
    q.textOut(t)
    q.setCharSpace(0)
    c.drawText(q)
    return x+w

def wrap(x,y,w,copy,size=11.2,leading=15.2,face=S,colour=INK):
    line=''
    for word in copy.split():
        trial=(line+' '+word).strip()
        if width(trial,face,size)>w and line:
            text(x,y,line,size,face,colour)
            y+=leading
            line=word
        else: line=trial
    if line: text(x,y,line,size,face,colour)
    return y

def seg(x,y,x1,y1,color=RULE,lw=.6):
    c.setLineWidth(lw)
    c.setStrokeColor(HexColor(color))
    c.line(x,H-y,x1,H-y1)

def dot(x,y,r,colour=INK):
    c.setFillColor(HexColor(colour))
    c.circle(x,H-y,r,fill=1,stroke=0)

def box(x,y,w,h,colour):
    c.setFillColor(HexColor(colour))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)

def kicker(x,y,t,col=GRAY,align='left',size=9.0):
    return text(x,y,t,size,M,col,align,tracking=.43)

def frame(pg,title):
    box(0,0,W,H,PAPER)
    dot(L+3,36,3.0,ACCENT)
    kicker(L+14,39,'KAIROS OUTREACH',INK)
    kicker(R,39,title,INK,'right')
    seg(L,50,R,50,INK,.8)
    seg(L,789,R,789,INK,.75)
    text(L,808,'Maria Sushcheva',9.3,B)
    text(L+88,808,'ITMO University  /  Social Media Analytics, Agents & LLMs',9.1,S,GRAY)
    kicker(R,808,f'0{pg} / 04',INK,'right',9.2)

def envelope(x,y,w,kind):
    h=w*.66
    if kind==2:
        c.saveState()
        c.setDash(2.4,1.8)
        c.setStrokeColor(HexColor('#858682'))
        c.setLineWidth(.9)
        c.rect(x,H-y-h,w,h,stroke=1,fill=0)
        c.restoreState()
        return
    if kind==0:
        edge=PAPER
        box(x,y,w,h,ACCENT)
    else:
        edge='#797d79'
        c.setStrokeColor(HexColor(edge))
        c.setLineWidth(.95)
        c.rect(x,H-y-h,w,h,stroke=1,fill=0)
    line=1.25 if kind==0 else .85
    seg(x,y+.8,x+w*.5,y+h*.62,edge,line)
    seg(x+w*.5,y+h*.62,x+w,y+.8,edge,line)
    seg(x+.2,y+h-.3,x+w*.355,y+h*.455,edge,line*.88)
    seg(x+w-.2,y+h-.3,x+w*.645,y+h*.455,edge,line*.88)

def page1():
    frame(1,'LAB 02    /    REPLY PREDICTION')
    x=text(L-1,123,'Who writes',59,B,INK,tracking=-2.7)
    text(x+12,123,'back?',61,I,RED,tracking=-2.5)
    wrap(L,160,R-L,"Who will reply within 60 days of a B2B email or LinkedIn message? I tested whether it helps to choose training examples from the same campaign.",14.2,20,T)
    seg(L,217,R,217)
    kicker(L,238,'THE TEST SPLIT',INK)
    kicker(R,238,'ONE ENVELOPE PER CAMPAIGN',GRAY,'right')
    ew=22
    dx=(R-L-ew)/16
    for j in range(85):
        envelope(L+j%17*dx,257+(j//17)*22,ew,0 if j<38 else 1 if j<82 else 2)
    for x,label,k in [(L,"38 with both outcomes",0),(L+185,"44 with one outcome",1),(L+357,"3 with no test recipients",2)]:
        envelope(x,381,12,k)
        text(x+19,389,label,9.1,S,GRAY)
    wrap(L,418,R-L,"Of 27,495 person–campaign pairs across 85 campaigns, 647 led to a reply. To earn a point, the model must rank a replier above a non-replier in the same campaign. In the test split, 38 campaigns supplied 3,515 such comparisons.",11.4,15.5)
    seg(L,472,R,472,INK,.85)
    kicker(L,495,'THE RESULT',INK)
    text(L-1,548,'0.7252',55,I,RED,tracking=-1.05)
    text(L,577,'Test AUC within campaigns',11.4,B)
    text(L,594,'95% interval  0.6507 to 0.7808',10.4,S,GRAY)
    xx=L+230
    kicker(xx,495,'MODEL')
    kicker(R-72,495,'VAL',GRAY,'right')
    kicker(R,495,'TEST',GRAY,'right')
    rows=[('Course baseline',.73807947,.73044097),('Trees + cosine',.7455298,.71763869),('Matched forest',.77731788,.7251778)]
    for j,(label,val,test) in enumerate(rows):
        yy=523+j*32
        seg(xx,yy-18,R,yy-18)
        face=B if j==2 else S
        color=RED if j==2 else INK
        text(xx,yy,label,11,face,color)
        text(R-72,yy,f'{val:.4f}',11,face,color,'right')
        text(R,yy,f'{test:.4f}',11,face,color,'right')
    seg(xx,599,R,599)
    text(L,638,'The lead on validation disappeared on test.',19.5,T,INK,tracking=-.52)
    y=wrap(L,666,R-L,"The matched forest beat the baseline by 0.0392 on validation. On test it finished 0.0053 behind. It improved on my first experiment by 0.0075, but the difference from the course baseline is too small to call a reliable gain or loss.",11.4,15.4)
    if y>720: raise ValueError(y)
    seg(L,727,R,727)
    wrap(L,746,R-L,"I had already seen the test results of my first model. I selected the new model using validation alone. This second experiment uses the same recipients, so the test comparison is exploratory.",10.15,13.8,S,GRAY)
    c.showPage()

LABELS={"style":"Activity + style","profile":"Extended profiles","baseline":"Course baseline",
        "logit":"Logistic regression","forest":"Random forest","sample":"Matched forest",
        "search":"BM25 + graph scores","fusion":"Reciprocal rank fusion","knn":"Text neighbours","svm":"Linear SVM"}

def decisions():
    frame(2,'EXPERIMENTS    /    DECISIONS')
    x=text(L,103,'Why I tried',42,B,INK,tracking=-1.85)
    text(x+11,103,'sampling',42,I,RED,tracking=-1.25)
    wrap(L,141,R-L,"Two people can receive the same pitch. My first guess was that the one who had already written about its subject would be more likely to reply.",12.9,17.7,T)
    seg(L,184,R,184,INK,.85)
    kicker(L,206,'01    FIRST EXPERIMENT',RED)
    text(L,234,'Did matching the words help?',18.5,T,INK,tracking=-.35)
    y=wrap(L,258,R-L,"I compared each planned message with the recipient’s profile and posts. My first model reached 0.7455 on validation. To see which features earned that score, I removed the seven cosine similarities and kept the tree settings fixed. AUC went up to 0.7497. I kept the activity and style features for the next round.",11.25,15.2)
    if y>309: raise ValueError(y)
    seg(L,329,R,329)
    kicker(L,351,'02    SECOND EXPERIMENT',RED)
    text(L,379,'Could a rare shared word matter more?',18.5,T,INK,tracking=-.35)
    y=wrap(L,404,R-L,"I used BM25 to give more weight to uncommon words. I also counted shared terms, measured overlap with Jaccard and downweighted common terms with Adamic–Adar. Together they lifted the profile model from 0.7305 to 0.7379. Voting among up to 45 text neighbours scored only 0.6030. I kept the overlap scores as inputs to a forest alongside profile and activity features.",11.25,15.2)
    if y>469: raise ValueError(y)
    seg(L,486,R,486)
    kicker(L,508,'03    TRAINING EXAMPLES',RED)
    text(L,536,'Which non-replies should the forest see?',18.5,T,INK,tracking=-.35)
    y=wrap(L,561,R-L,"The training set had about 42 non-replies per reply. The metric only compares people in the same campaign, so I tried drawing non-replies from that campaign. Repeating the draw let the forest see different people each time. I chose this model because it led the nine candidates on the official validation split.",11.25,15.2)
    if y>612: raise ValueError(y)
    seg(L,629,R,629,INK,.8)
    kicker(L,651,'FOLLOW-UP CHECK    /    VALIDATION ONLY',INK)
    a=read('sampling_check.csv')[0]
    for j,(label,field) in enumerate([('Same campaign','matched_auc'),('All campaigns','pooled_auc')]):
        yy=687+49*j
        text(L,yy,format(float(a[field]),'.4f'),23.8,I,RED if not j else INK,tracking=-.5)
        text(L,yy+15,label,9.7,B,GRAY)
    diff,lo,hi=[float(a[k]) for k in ('matched_minus_pooled','lo','hi')]
    y=wrap(L+137,675,R-L-137,"After selection I drew the same number of non-replies from all training campaigns, keeping the repliers, features, tree settings and forest seeds fixed. The difference was "+f"{diff:+.4f} AUC (paired 95% interval {lo:+.4f} to {hi:+.4f})."+" I found no clear benefit from restricting the draw. I kept the original choice and never scored this follow-up on test.",10.9,14.7)
    if y>775: raise ValueError(y)
    c.showPage()


def page3():
    frame(3,'METHODS    /    VALIDATION')
    x=text(L,104,'Choosing the',42,B,INK,tracking=-1.9)
    text(x+12,104,'negatives',42,I,RED,tracking=-1.3)
    y=wrap(L,140,R-L,"The training set contains 514 replies and 21,615 non-replies. I borrowed a rule from Tutorial 1–2 and added one condition of my own. Each negative example had to come from the same campaign as the reply.",12.8,17.8,T)
    if y>185: raise ValueError(y)
    for xx,num,heading,copy in [(L,'01','Stay in one campaign','I kept every reply and drew up to two non-replies per reply from the same campaign. One draw contained 1,535 rows.'),
         (L+180,'02','Repeat the draw','I made 16 draws and trained a 36-tree random forest on each. I averaged the scores for every recipient.'),
         (L+356,'03','Keep the split fixed','Each person stayed in one split. I scored all 2,639 validation rows and all 2,727 test rows.')]:
        seg(xx,200,xx+151,200,INK,.8)
        text(xx,220,num,10.5,M,RED)
        text(xx+22,220,heading,10.9,B,INK,tracking=-.15)
        wrap(xx,239,153,copy,10.25,13.3)
    seg(L,321,R,321,INK,.85)
    text(L,349,'Nine candidates and the baseline',19.2,T,INK,tracking=-.55)
    kicker(L,377,'MODEL')
    kicker(R-64,377,'TRAIN CV',GRAY,'right',8.6)
    kicker(R,377,'VAL',GRAY,'right',8.6)
    rows=sorted(read('validation.csv'),key=lambda a:-float(a['val_auc']))
    x0,x1=L+158,L+357
    def ix(a):return x0+(a-.50)/.4*(x1-x0)
    for tick in [.50,.60,.70,.80,.90]:
        text(ix(tick),377,f'{tick:.2f}',8.5,S,GRAY,'center')
        seg(ix(tick),386,ix(tick),620,'#dfddd6',.55)
    for i,r in enumerate(rows):
        yy=401+23.4*i
        tag=r["method"]
        col=RED if tag=="sample" else INK
        face=B if tag in ("baseline","sample") else S
        text(L,yy,LABELS[tag],10.75,face,col)
        seg(ix(float(r['lo'])),yy-3.6,ix(float(r['hi'])),yy-3.6,
            RED if tag=='sample' else '#898a83',1.25)
        dot(ix(float(r["val_auc"])),yy-3.6,3.65 if tag=='sample' else 2.85,col)
        text(R-64,yy,'%.4f'%float(r['train_oof']),10.75,face,col,'right')
        text(R,yy,'%.4f'%float(r['val_auc']),10.75,face,col,'right')
    seg(L,625,R,625)
    wrap(L,643,R-L,"Dots show validation AUC. Lines show 95% intervals from 1,000 campaign resamples. Train CV pools comparisons within the held-out portion of each of three person-grouped training folds.",9.9,13,S,GRAY)
    text(L,692,'Would I pick the same model twice?',17.6,I,INK,tracking=-.4)
    bottom=wrap(L,714,R-L,"On the training folds I would have picked reciprocal rank fusion. On the official validation split the matched forest came first. With only 59 validation replies, I would be cautious about treating the precise ordering as stable. The two forests also differ in leaf size and tree count, so their gap cannot be attributed to sampling alone.",10.95,14.4)
    if bottom>778: raise ValueError(bottom)
    c.showPage()


def page4():
    frame(4,'TEST    /    ERROR ANALYSIS')
    x=text(L,103,'19 wins,',42,B,INK,tracking=-1.85)
    text(x+10,103,'16 losses.',42,I,RED,tracking=-1.35)
    wrap(L,139,R-L,"The forest won more campaigns than it lost. Two campaigns accounted for 105 of the 166 points it lost to the baseline.",13,18,T)
    kicker(L,201,'CHANGE IN COMPARISON POINTS PER CAMPAIGN',INK)
    dot(R-110,198,3.2,INK)
    text(R-102,201,'Loss',9.6,S)
    dot(R-58,198,3.2,ACCENT)
    text(R-50,201,'Gain',9.6,S)
    effects=read('campaign_effects.csv')
    v=[float(r['change']) for r in effects]
    def yy(point): return 273-2.27*point
    for tick in [-40,-20,0,20]:
        text(L+23,yy(tick)+3,str(tick),8.6,S,GRAY,'right')
        seg(L+30,yy(tick),R,yy(tick),GRAY if tick==0 else RULE,.6)
    step=(R-L-30)/len(v)
    for i,points in enumerate(v):
        x=L+30+step*i+1.35
        if points==0:
            dot(x+step/2-1.35,yy(0),2.2,'#848780')
        else:
            box(x,yy(max(points,0)),step-2.7,abs(points)*2.27,ACCENT if points>0 else INK)
    text(L+30+step*.5,411,"−54",9,B,INK,"center")
    text(L+30+step*1.5+3,400,"−51",9,B,INK,"center")
    text(R,418,"Each bar is one campaign. Three grey dots mark ties.",9.6,S,GRAY,'right')
    seg(L,434,R,434,INK,.85)
    text(L,470,'How 18.5 points changed the result',19.8,T,INK,tracking=-.5)
    y=wrap(L,496,R-L,"Every correct ordering earns one point. A tie earns half. Across the 19 wins the model gained 147.5 points, but it lost 166 across the other 16. The net change is −18.5 / 3,515 = −0.0053 AUC. The 95% paired interval runs from −0.0514 to +0.0509, using 5,000 resamples of the same campaigns for both models.",11.25,15.2)
    if y>560:raise ValueError(y)
    seg(L,569,R,569)
    text(L,594,'Why the losses mattered',15.8,I,INK,tracking=-.2)
    text(L+266,594,'What I would change',15.8,I,INK,tracking=-.2)
    y1=wrap(L,617,236,"One campaign supplied 20.7% of all test comparisons. A win in a small campaign could be worth just one point. Counting wins alone would have given me the wrong answer about which model ranked people better overall.",10.55,14.2)
    y2=wrap(L+266,617,241,"The posts predate outreach, but some profiles were captured later. I would collect profiles at send time, freeze the forest and test it on a new set of people. I would also distinguish interest from polite refusals. Both count as replies here.",10.55,14.2)
    if max(y1,y2)>717:raise ValueError((y1,y2))
    seg(L,720,R,720)
    text(L,739,"Sources",9.8,B,INK)
    url="https://github.com/Danil482/lab2_dataset/tree/e07f24ba7980c16419546e4646961e65dd707bd3"
    last=text(L+48,739,"Kairos Outreach, SOMIN / ITMO (2026)  ·  Data protocol and evaluator",9.6,B,RED)
    c.linkURL(url,(L+48,H-742,last,H-728),relative=0,thickness=0)
    wrap(L,755,R-L,"Lecture 2, slides 25–29 and 37–38. Lecture 3, part 1, slides 14–16 and 21, and part 2, slide 37. Tutorial 1–2, Q3–4 and Q7. Tutorial 3, Q2–3. Tutorial 4, Q3–4.",9.55,12.8,S,GRAY)
    c.showPage()


if __name__=="__main__":
    a=read('metrics.csv')
    assert [round(float(r['auc']),4) for r in a]==[.7381,.7773,.7304,.7252]
    assert len(read('campaign_effects.csv'))==38
    c=canvas.Canvas(str(ROOT/'Kairos_Report_v2.pdf'),pagesize=A4,pageCompression=1)
    c.setTitle("Who writes back? | Kairos Outreach")
    c.setAuthor("Maria Sushcheva")
    c.setSubject("Social Media Analytics, Agents & LLMs · Lab 2")
    page1()
    decisions()
    page3()
    page4()
    c.save()
