"""Build portrait-data.js from photo.jpg.  Run:  python tools/build_krishna.py
All outlines below are in the coordinates of the photo resized to 900x900.
For a different photo, re-trace them."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
COLS, ROWS, W, H = 220, 92, 1024, 576
RAMP = " .,:;-~=+*!?#%@08&$"
HAIR, FACE, LENS_L, LENS_R, HAND, BODY = 1, 2, 3, 4, 6, 7

# person outline (everything outside becomes black)
PERSON = [(375,255),(398,215),(440,197),(480,215),(505,255),(522,300),(535,345),(555,390),
 (600,420),(622,465),(615,515),(590,535),(600,620),(615,700),(640,770),(670,820),(668,840),
 (640,835),(625,800),(600,740),(570,660),(548,640),(540,700),(530,780),(540,900),(215,900),
 (200,820),(205,700),(225,580),(255,520),(280,470),(305,420),(298,385),(300,340),(325,325),
 (355,335),(370,310),(366,285)]
HAIR_P = [[(375,255),(398,215),(440,197),(480,215),(505,255),(522,300),(535,345),(555,392),
           (515,385),(498,345),(497,300),(478,260),(445,235),(415,245),(392,275),(385,300),(366,295)],
          [(366,295),(388,300),(390,350),(400,385),(365,410),(355,380),(372,340)]]
FACE_P = [(392,272),(415,245),(445,237),(478,262),(496,300),(494,345),(472,378),(448,388),
          (418,370),(398,340),(388,300)]
HAND_P = [(298,385),(300,340),(325,325),(362,322),(392,312),(398,325),(372,340),(382,365),
          (365,410),(335,440),(315,500),(300,600),(262,600),(268,520),(295,440),(310,415)]
LENS = {LENS_L: (404,323,22,19), LENS_R: (459,310,26,21)}   # cx, cy, rx, ry

S, OX, OY = 1.6, 640 - 444*1.6, 30 - 198*1.6   # photo -> canvas
def tr(p): return [(OX+x*S, OY+y*S) for x, y in p]
def mask(polys):
    m = Image.new('L', (W, H), 0); d = ImageDraw.Draw(m)
    for p in polys: d.polygon(tr(p), fill=255)
    return np.array(m) > 127

src = Image.open(ROOT/'photo.jpg').convert('L').resize((900,900), Image.LANCZOS)
src = src.filter(ImageFilter.UnsharpMask(radius=4, percent=140, threshold=2))
canvas = src.transform((W,H), Image.AFFINE, (1/S,0,-OX/S, 0,1/S,-OY/S), Image.BICUBIC)
gray = np.array(canvas, float)
# local contrast, so the black top and dark hair stay visible
blur = np.array(canvas.filter(ImageFilter.GaussianBlur(9)), float)
gray = np.clip(gray + (gray-blur)*0.35, 0, 255)
smooth = np.array(canvas.filter(ImageFilter.GaussianBlur(2)), float)

person, hairm, facem, handm = mask([PERSON]), mask(HAIR_P), mask([FACE_P]), mask([HAND_P])
edge = np.array(Image.fromarray((person*255).astype(np.uint8)).filter(ImageFilter.MinFilter(13))) > 127

cells = []
for r in range(ROWS):
    for c in range(COLS):
        x0, x1 = int(c*W/COLS), int((c+1)*W/COLS)
        y0, y1 = int(r*H/ROWS), int((r+1)*H/ROWS)
        x, y = (x0+x1)//2, (y0+y1)//2
        if not person[y, x]: continue
        v = gray[y0:y1, x0:x1].mean() / 255
        reg, hw, hs, hz, u, vv = BODY, 0, 0, 0, 0, 0
        for k, (cx, cy, rx, ry) in LENS.items():
            du = (x-(OX+cx*S))/(rx*S); dv = (y-(OY+cy*S))/(ry*S)
            if du*du+dv*dv <= 1:
                reg, u, vv = k, round(du*100), round(dv*100)
                v = 0.95 if du*du+dv*dv > 0.62 else 0.07      # bright frame, dark glass
        if reg == BODY:
            if handm[y, x]:   reg, v = HAND, v**0.8
            elif facem[y, x]: reg, v = FACE, min(1, max(0, (v-0.12)*1.15))
            elif hairm[y, x]:
                reg, v = HAIR, 0.16 + v**0.7*0.85
                down = min(1, max(0, (y-30)/200))
                hw = round(100*(0.1+0.4*down))               # gentle sway, photo hair is short on canvas
                hz = 1 if x < 640 else 2
                hs = int(x/24) % 10
                u = 0 if edge[y, x] else 1
            else:
                v = 0.09 + v**0.75*0.95
        v = min(1, max(0, v))
        if v < 0.04: continue
        idx = max(1, int(v**0.9*(len(RAMP)-1)))
        cells.append([c, r, idx, int(min(255, 40+v*215)), reg, hw, hs, hz, u, vv])

def eye(k):
    cx, cy, rx, ry = LENS[k]
    return {'cx':(OX+cx*S)/W, 'cy':(OY+cy*S)/H, 'rx':rx*S/W, 'ry':ry*S/H}
fx, fy = OX+444*S, OY+325*S
data = {'cols':COLS,'rows':ROWS,'srcW':W,'srcH':H,'ramp':RAMP,'faceCenter':[fx/W, fy/H],
        'eyes':{'left':eye(LENS_L),'right':eye(LENS_R)},'cells':cells}
(ROOT/'portrait-data.js').write_text('window.PORTRAIT_DATA = '+json.dumps(data, separators=(',',':'))+';\n')
print('cells:', len(cells))
