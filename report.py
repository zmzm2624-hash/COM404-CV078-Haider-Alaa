import csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit

def read(name):
    with open('results/'+name+'.csv') as f:
        return list(csv.DictReader(f))
a,b=read('metrics')
rows=read('counts')
c=Canvas('CV078_Report.pdf',pagesize=(595,842))
c.setTitle('Ship Detection in Satellite Images')
def line(y,t,size=12,bold=False,x=60,center=False):
    c.setFont('Times-Bold' if bold else 'Times-Roman',size)
    (c.drawCentredString if center else c.drawString)(x,842-y,t)
def para(y,t):
    for s in simpleSplit(t,'Times-Roman',12,475):
        line(y,s)
        y+=17
    return y+10
def heading(y,t):
    line(y,t,13,True)
def end(n):
    line(805,str(n),11,False,297,True)
    c.showPage()
line(62,'Ship Detection in Satellite Images',17,True,297,True)
line(86,'Al-Farabi University     |     COM404 Computer Vision     |     CV-078',12,False,297,True)
line(108,'Haider Alaa Mani Bunwan Al-Lami',12,False,297,True)
heading(154,'1. Problem')
para(178,'The aim of this project is to find ships in satellite images of two harbours. The first task is to decide whether a small image contains a ship. The second task is to locate ships in a full image and compare the number of detections with a visual count.')
heading(262,'2. Data and source')
y=para(286,'The Ships in Satellite Imagery dataset contains 4,000 images of 80 × 80 pixels. There are 1,000 images with ships and 3,000 without ships. It also includes four scenes from Long Beach and four from San Francisco Bay.')
line(y,'Robert Hammell, Ships in Satellite Imagery, Kaggle.',11)
url='https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery'
line(y+17,url,11)
c.linkURL(url,(60,842-y-20,405,842-y-6))
heading(415,'3. Method')
y=para(439,'I used 3,200 small images for training and kept 800 for testing. The test set contained 200 ship images and 600 images without ships. I converted each image to grayscale and used the histogram of oriented gradients (HOG) to describe the direction of edges.')
y=para(y,'I trained a linear support vector machine (SVM) on 2,400 images. I then tested it on 800 additional training images without ships. The model gave 206 of these images a score above -1, including 23 false positives. I added the 206 difficult examples to the training set and trained the model again. This step is called hard-negative mining.')
y=para(y,'For each full scene, I moved an 80 × 80 pixel window across the image in steps of eight pixels. I kept windows with a score of at least 0.30 and checked for a bright, elongated object surrounded by a fairly uniform background.')
y=para(y,'Several windows can cover the same vessel. I used non-maximum suppression (NMS) to keep the higher-scoring box when the overlap exceeded an intersection over union of 0.20.')
print(y)
end(1)
heading(63,'4. Results')
y=para(89,f"The final model classified {int(b['TN'])+int(b['TP'])} of the 800 test images correctly. Accuracy increased from {float(a['accuracy']):.3%} to {float(b['accuracy']):.2%} after hard-negative mining. The final ROC-AUC was {float(b['auc']):.5f}.")
para(y,f"False positives decreased from {a['FP']} to {b['FP']}, while the number of missed ships increased from {a['FN']} to {b['FN']}. The model detected {b['TP']} of the 200 ship images.")
heading(213,'5. Ship counts in full scenes')
line(238,'The visual count includes open-water hulls about 40 pixels or longer, excluding wakes.')
c.setLineWidth(.45)
for i in range(11):
    c.line(60,842-258-25*i,535,842-258-25*i)
for x in (60,245,390,535):
    c.line(x,842-258,x,842-508)
for i,t in enumerate(['Scene','Detected','Visual count']):
    line(275,t,12,True,[152,317,462][i],True)
for i,r in enumerate(rows+[dict(scene='Total',detected=sum(int(r['detected']) for r in rows),visual='')]):
    y=300+i*25
    title=r['scene'].replace('sfbay_','San Francisco Bay ').replace('lb_','Long Beach ')
    line(y,title,12,i==8,152,True)
    line(y,str(r['detected']),12,i==8,317,True)
    if r['visual']:
        line(y,r['visual'],12,False,462,True)
    elif i==8 and all(t['visual'] for t in rows):
        line(y,str(sum(int(t['visual']) for t in rows)),12,True,462,True)
heading(553,'6. Analysis and limitations')
det=sum(int(r['detected']) for r in rows)
vis=sum(int(r['visual']) for r in rows)
mae=sum(abs(int(r['difference'])) for r in rows)/len(rows)
y=para(578,f'The detector returned {det} boxes for {vis} visually identified ships. The mean absolute error was {mae:.2f} ships per scene. Long Beach 1 and 4 each had four extra detections. Bright wakes and breakwaters were sometimes mistaken for ships.')
y=para(y,'In Long Beach 3, the detector missed a long vessel near the bottom of the image. A fixed window cannot capture every hull size. The filters were adjusted on these scenes, so the results may change in other harbours.')
heading(715,'Use of AI')
para(739,'I used ChatGPT to help write and test the code, count ships in the satellite images')
end(2)
c.save()
