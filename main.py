"""COM404 CV-078. Run from the project directory."""
from pathlib import Path
import csv
import os
import zipfile
import urllib.request
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt

data = Path(os.getenv('SHIPS_DATA', 'data'))
out = Path('results')
out.mkdir(exist_ok=True)
url = 'https://www.kaggle.com/api/v1/datasets/download/rhammell/ships-in-satellite-imagery'
if not list(data.rglob('0__*.png')):
    data.mkdir(exist_ok=True, parents=True)
    archive = data / 'ships.zip'
    if not archive.exists():
        urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(data, [p for p in z.namelist() if p.endswith('.png')])

chips = sorted(list(data.rglob('0__*.png')) + list(data.rglob('1__*.png')))
scenes = sorted(list(data.rglob('lb_*.png')) + list(data.rglob('sfbay_*.png')))
assert len(chips) == 4000 and len(scenes) == 8, 'Check the extracted dataset'
hog = cv2.HOGDescriptor((80,80), (16,16), (8,8), (8,8), 9)
X = np.array([hog.compute(cv2.imread(str(f), 0)).ravel() for f in chips])
y = np.array([int(f.name[0]) for f in chips])
train, test = train_test_split(np.arange(len(y)), test_size=800, stratify=y, random_state=78)
# Reserve training negatives for mining. The test set never enters this loop.
neg = train[y[train] == 0]
pool = neg[:800]
base = np.concatenate([train[y[train] == 1], neg[800:]])
def fit(ids):
    return LinearSVC(C=0.1, dual=True, random_state=78, max_iter=10000).fit(X[ids], y[ids])

first = fit(base)
scores = first.decision_function(X[pool])
hard = pool[scores > -1]  # negatives inside the margin or misclassified
model = fit(np.concatenate([base, hard]))
print('Mined', len(hard), 'including', sum(scores>=0), 'false positives')
fig, ax = plt.subplots(figsize=(5,4))
with open(out/'metrics.csv','w') as f:
    w = csv.writer(f)
    w.writerow(['stage','training_chips','accuracy','auc','TN','FP','FN','TP'])
    for name, clf, size in [('Initial', first, len(base)), ('Final', model, len(base)+len(hard))]:
        s = clf.decision_function(X[test])
        pred = s >= 0
        row = [name,size,accuracy_score(y[test],pred),roc_auc_score(y[test],s),
               *confusion_matrix(y[test],pred).ravel()]
        print(*row)
        w.writerow(row)
        fp,tp,_ = roc_curve(y[test],s)
        ax.plot(fp,tp,label=f'{name} AUC {row[3]:.4f}')
ax.plot([0,1],[0,1],'--',color='gray')
ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC on 800 held-out chips')
ax.legend()
fig.tight_layout()
fig.savefig(out/'roc.png',dpi=160)
plt.close(fig)

# OpenCV evaluates the linear score for every window using shared HOG blocks.
hog.setSVMDetector(np.r_[model.coef_[0],model.intercept_].astype('float32'))
threshold = float(os.getenv('SHIP_THRESHOLD','0.30'))
with open('reference.csv') as f:
    refs = {r['scene']:int(r['visual']) for r in csv.DictReader(f)}
with open(out/'counts.csv','w') as f, open(out/'boxes.csv','w') as b:
    counts, boxes = csv.writer(f), csv.writer(b)
    counts.writerow(['scene','visual','detected','difference'])
    boxes.writerow(['scene','x','y','width','height','score'])
    for path in scenes:
        img = cv2.imread(str(path))
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        points, weights = hog.detect(gray, hitThreshold=threshold, winStride=(8,8))
        # Check for a relatively uniform water background around each candidate.
        # Use corner pixels so long vessels can reach the window edges.
        candidates, filtered = [], []
        for (x,y0),score in zip(points,weights):
            patch = gray[y0:y0+80,x:x+80]
            corners = np.r_[patch[:12,:12],patch[:12,-12:],patch[-12:,:12],patch[-12:,-12:]]
            if corners.std() > 9 or corners.mean() > 115:
                continue
            if x<32 or y0<32: continue
            context = gray[y0-32:y0+112,x-32:x+112]
            mask = (context > corners.mean()+25).astype('uint8')
            contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            hull = max(contours,key=cv2.contourArea)
            (cx,cy),dims,_ = cv2.minAreaRect(hull)
            width,length = sorted(dims)
            if 38 <= length <= 125 and 6 <= width <= 30 and length > 2*width and abs(cx-72)<18 and abs(cy-72)<18:
                candidates.append([int(x),int(y0),80,80])
                filtered.append(float(score))
        weights = filtered
        keep = cv2.dnn.NMSBoxes(candidates,list(weights),threshold,0.20)
        key = path.stem
        for i in np.asarray(keep,dtype=int).ravel():
            x,y0,w,h = candidates[i]
            boxes.writerow([key,x,y0,w,h,round(weights[i],4)])
            cv2.rectangle(img,(x,y0),(x+w-1,y0+h-1),(45,240,110),4)
        row = [key,refs[key],len(keep),len(keep)-refs[key]]
        counts.writerow(row)
        print(*row)
        cv2.imwrite(str(out/(key+'.jpg')), img,[cv2.IMWRITE_JPEG_QUALITY,90])

# Number the visually selected hulls separately from the detector output.
with open("centres.csv") as file:
    centres = list(csv.DictReader(file))
for path in scenes:
    img = cv2.imread(str(path))
    marks = [r for r in centres if r["scene"] == path.stem]
    assert len(marks) == refs[path.stem]
    for r in marks:
        x,y = int(r["x"]),int(r["y"])
        cv2.circle(img,(x,y),55,(0,225,255),3)
        pos = (x+46,y-37)
        cv2.putText(img,r["id"],pos,0,1.25,(0,0,0),7)
        cv2.putText(img,r["id"],pos,0,1.25,(0,225,255),3)
    cv2.imwrite(str(out/("visual_"+path.stem+".jpg")),img,[cv2.IMWRITE_JPEG_QUALITY,85])
