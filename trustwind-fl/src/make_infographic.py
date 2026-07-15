from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 2300
BG = (248, 252, 255)
BLUE = (33, 96, 169)  # #2160A9
DARK = (15, 35, 60)
TEXT = (0, 0, 0)
TEAL = (38, 150, 140)
GREEN = (61, 145, 92)
ORANGE = (238, 143, 64)
PURPLE = (100, 82, 170)
LIGHT_BLUE = (230, 244, 255)
LIGHT_GREEN = (231, 247, 238)
LIGHT_ORANGE = (255, 244, 226)
LIGHT_RED = (255, 237, 237)
GREY = (225, 232, 240)

font_serif_bold = "/usr/share/fonts/truetype/pt/PTF75F.ttf"
font_serif = "/usr/share/fonts/truetype/pt/PTF55F.ttf"
font_sans = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font_sans_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(path, size):
    return ImageFont.truetype(path, size)


def centered(draw, xy, text, fnt, fill, max_width=None, line_spacing=8):
    x, y = xy
    lines = text.split("\n")
    total_h = sum(draw.textbbox((0, 0), line, font=fnt)[3] for line in lines) + line_spacing * (len(lines)-1)
    yy = y - total_h/2
    for line in lines:
        bb = draw.textbbox((0,0), line, font=fnt)
        draw.text((x - (bb[2]-bb[0])/2, yy), line, font=fnt, fill=fill)
        yy += (bb[3]-bb[1]) + line_spacing


def rounded_box(draw, box, radius=22, fill=(255,255,255), outline=BLUE, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, p1, p2, fill=BLUE, width=5):
    draw.line([p1, p2], fill=fill, width=width)
    x1,y1=p1; x2,y2=p2
    # simple arrow head
    import math
    ang=math.atan2(y2-y1,x2-x1)
    l=18
    pts=[(x2,y2),(x2-l*math.cos(ang-math.pi/6), y2-l*math.sin(ang-math.pi/6)),(x2-l*math.cos(ang+math.pi/6), y2-l*math.sin(ang+math.pi/6))]
    draw.polygon(pts, fill=fill)


def make():
    img = Image.new('RGB', (W,H), BG)
    draw = ImageDraw.Draw(img)
    title_f = font(font_serif_bold, 66)
    sub_f = font(font_sans, 30)
    h_f = font(font_serif_bold, 40)
    box_h = font(font_sans_bold, 27)
    small = font(font_sans, 22)
    tiny = font(font_sans, 18)
    metric_f = font(font_serif_bold, 58)

    # Title
    title = "Federated Learning-Based Predictive Maintenance\nfor Wind Turbine Components"
    centered(draw, (W/2, 105), title, title_f, BLUE, line_spacing=12)
    centered(draw, (W/2, 210), "Course implementation summary based on distributed SCADA-style sensor data", sub_f, TEXT)
    draw.line((90, 255, W-90, 255), fill=(188,215,240), width=3)

    # Architecture boxes
    y0=315
    centered(draw, (W/2, y0-42), "Federated Training Flow", h_f, DARK)
    farm_boxes=[(90, y0+20, 390, y0+180), (90, y0+235, 390, y0+395), (90, y0+450, 390, y0+610)]
    for idx, b in enumerate(farm_boxes):
        rounded_box(draw, b, fill=LIGHT_BLUE, outline=BLUE, width=4)
        centered(draw, ((b[0]+b[2])/2, b[1]+35), f"Farm {chr(65+idx)}", box_h, BLUE)
        centered(draw, ((b[0]+b[2])/2, b[1]+95), "Local SCADA data\n+ fault labels", small, TEXT)
        centered(draw, ((b[0]+b[2])/2, b[1]+137), "raw data stays local", tiny, (60,60,60))
    server=(620, y0+185, 980, y0+445)
    rounded_box(draw, server, fill=(255,249,241), outline=ORANGE, width=5)
    centered(draw, ((server[0]+server[2])/2, server[1]+60), "Aggregation Server", box_h, DARK)
    centered(draw, ((server[0]+server[2])/2, server[1]+125), "FedAvg combines\nclient model updates", small, TEXT)
    centered(draw, ((server[0]+server[2])/2, server[1]+202), "no raw sensor table is sent", tiny, (65,65,65))
    global_box=(1180, y0+210, 1510, y0+420)
    rounded_box(draw, global_box, fill=LIGHT_GREEN, outline=GREEN, width=5)
    centered(draw, ((global_box[0]+global_box[2])/2, global_box[1]+80), "Global Risk Model", box_h, DARK)
    centered(draw, ((global_box[0]+global_box[2])/2, global_box[1]+142), "sent back to clients\nfor fault-risk scoring", small, TEXT)
    for b in farm_boxes:
        arrow(draw, (b[2]+25,(b[1]+b[3])/2), (server[0]-18,(server[1]+server[3])/2), fill=TEAL, width=5)
    arrow(draw, (server[2]+20,(server[1]+server[3])/2), (global_box[0]-20,(global_box[1]+global_box[3])/2), fill=ORANGE, width=5)
    for b in farm_boxes:
        arrow(draw, (server[0]-10,(server[1]+server[3])/2+22), (b[2]+18,(b[1]+b[3])/2+40), fill=BLUE, width=3)

    # Trust cards
    y=970
    centered(draw, (W/2,y-40), "Trustworthiness Elements Used in the Design", h_f, DARK)
    cards=[
        (90,y,455,y+160, "Privacy", "Training data remains inside\neach wind-farm client."),
        (505,y,870,y+160, "Reliability", "The global model is compared\nagainst local and centralized baselines."),
        (920,y,1285,y+160, "Explainability", "Sensor contribution charts help\ninterpret early fault warnings."),
        (1335,y,1510,y+160, "DP", "Noise test\nfor update\nprotection.")]
    for i,b in enumerate(cards):
        fill=[LIGHT_BLUE, LIGHT_GREEN, (239,250,249), LIGHT_ORANGE][i]
        outline=[BLUE, GREEN, TEAL, ORANGE][i]
        rounded_box(draw, b[:4], fill=fill, outline=outline, width=3)
        centered(draw, ((b[0]+b[2])/2, b[1]+42), b[4], box_h, outline)
        centered(draw, ((b[0]+b[2])/2, b[1]+104), b[5], tiny if i==3 else small, TEXT, line_spacing=5)

    # Component sensor mapping
    y=1220
    centered(draw, (W/2,y-40), "Component-to-Sensor Mapping", h_f, DARK)
    mapping=[
        (110,y+10,480,y+145,"Gearbox", "gearbox oil temperature\nvibration x/y"),
        (610,y+10,990,y+145,"Generator", "generator temperature\ngenerator speed"),
        (1110,y+10,1490,y+145,"Rotor / Operation", "wind speed, rotor speed\nactive/reactive power"),
        (360,y+185,730,y+320,"Bearing", "bearing temperature\nvibration pattern"),
        (860,y+185,1230,y+320,"Hydraulic System", "hydraulic pressure\noperating response")]
    for i,b in enumerate(mapping):
        outline=[BLUE, TEAL, BLUE, PURPLE, GREEN][i]
        rounded_box(draw,b[:4],fill=(255,255,255),outline=outline,width=3)
        centered(draw, ((b[0]+b[2])/2,b[1]+42), b[4], box_h, outline)
        centered(draw, ((b[0]+b[2])/2,b[1]+98), b[5], small, TEXT, line_spacing=4)

    # Results
    y=1640
    centered(draw, (W/2,y-40), "Reproducible Simulation Results", h_f, DARK)
    results_path=Path("results/metrics_summary.csv")
    if results_path.exists():
        res=pd.read_csv(results_path)
        fed=res[res['model']=='Federated FedAvg'].iloc[0]
        dp=res[res['model']=='FedAvg + DP'].iloc[0]
        cent=res[res['model']=='Centralized'].iloc[0]
        metrics=[
            ("Federated F1", f"{fed['f1']*100:.1f}%", BLUE),
            ("Federated Accuracy", f"{fed['accuracy']*100:.1f}%", GREEN),
            ("Fault Recall", f"{fed['recall']*100:.1f}%", PURPLE),
            ("FedAvg + DP F1", f"{dp['f1']*100:.1f}%", ORANGE),
        ]
    else:
        metrics=[("Federated F1","--",BLUE),("Accuracy","--",GREEN),("Recall","--",PURPLE),("DP F1","--",ORANGE)]
    x0=90
    for i,(label,value,col) in enumerate(metrics):
        b=(x0+i*380,y, x0+i*380+330,y+165)
        rounded_box(draw,b,fill=(255,255,255),outline=(190,210,230),width=2)
        centered(draw, ((b[0]+b[2])/2,b[1]+70), value, metric_f, col)
        centered(draw, ((b[0]+b[2])/2,b[1]+125), label, small, TEXT)
    note=(170,y+210,1430,y+315)
    rounded_box(draw,note,fill=(255,255,255),outline=(190,210,230),width=2)
    centered(draw,(W/2,y+262),"The numbers above are produced by running python -m src.run_experiment on the included synthetic SCADA-style dataset.",small,TEXT)

    # Steps to reproduce
    y=2030
    centered(draw, (W/2,y-40), "How to Reproduce", h_f, DARK)
    steps=["1. Install requirements", "2. Run experiment", "3. Check figures and results", "4. Upload repository to GitHub"]
    for i,s in enumerate(steps):
        b=(120+i*365,y, 420+i*365,y+105)
        rounded_box(draw,b,fill=(255,255,255),outline=BLUE if i%2==0 else TEAL,width=3)
        centered(draw,((b[0]+b[2])/2,(b[1]+b[3])/2),s,small,TEXT)
        if i<3: arrow(draw,(b[2]+16,(b[1]+b[3])/2),(b[2]+48,(b[1]+b[3])/2),fill=(100,140,180),width=3)

    centered(draw,(W/2,H-55),"Scope: course-level simulation. Real deployment requires validated turbine data, expert review, and site-specific safety approval.",tiny,(80,80,80))
    out=Path("figures/trustwind_fl_infographic.png")
    out.parent.mkdir(exist_ok=True)
    img.save(out, quality=95)
    print(out)

if __name__ == '__main__':
    make()
