import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data import CLASSES, load_split

def features(rows):
    X = [hog(np.array(Image.open(p).convert("L").resize((128, 128))),
             pixels_per_cell=(8, 8), cells_per_block=(2, 2)) for p, _ in rows]
    return np.array(X, dtype=np.float32), [y for _, y in rows]

train, test = load_split()
print("train", len(train), "test", len(test))
Xtr, ytr = features(train)
Xte, yte = features(test)
model = make_pipeline(StandardScaler(), PCA(200, random_state=42), SVC(C=10))
pred = model.fit(Xtr, ytr).predict(Xte)
print(classification_report(yte, pred, target_names=CLASSES, digits=3))
print(confusion_matrix(yte, pred))
