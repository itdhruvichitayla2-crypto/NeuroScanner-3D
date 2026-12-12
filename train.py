import os, torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models, transforms as T
from data import CLASSES, load_split

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = int(os.getenv("EPOCHS", 8))
base = [T.Lambda(lambda im: im.convert("L").convert("RGB")), T.Resize((224, 224))]
end = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
eval_tf = T.Compose(base + end)
train_tf = T.Compose(base + [T.RandomHorizontalFlip(), T.RandomAffine(10, (0.05, 0.05), (0.9, 1.1))] + end)

def make_model(pretrained=False):
    m = models.resnet18(weights="DEFAULT" if pretrained else None)
    m.fc = torch.nn.Linear(m.fc.in_features, 4)
    return m.to(DEVICE)

def loader(rows, tf, shuffle=False):
    return DataLoader(Data(rows, tf), batch_size=32, shuffle=shuffle)

class Data:
    def __init__(self, rows, tf): self.rows, self.tf = rows, tf
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        p, y = self.rows[i]
        return self.tf(Image.open(p)), y

def predict(model, dl):
    model.eval(); truth, pred = [], []
    with torch.no_grad():
        for x, y in dl:
            pred += model(x.to(DEVICE)).argmax(1).cpu().tolist(); truth += y.tolist()
    return truth, pred

def main():
    torch.manual_seed(42)
    train, test = load_split()
    train, val = train_test_split(train, test_size=0.15, random_state=42, stratify=[y for _, y in train])
    n = int(os.getenv("LIMIT", 0))          # quick test only
    if n: train, val, test = train[::len(train)//n], val[::len(val)//n], test[::len(test)//n]
    model = make_model(pretrained=not n)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    best = -1
    for epoch in range(EPOCHS):
        model.train()
        for x, y in loader(train, train_tf, True):
            opt.zero_grad()
            loss_fn(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
        t, p = predict(model, loader(val, eval_tf))
        acc = sum(a == b for a, b in zip(t, p)) / len(t)
        print(f"epoch {epoch + 1}: validation accuracy {acc:.3f}")
        if acc > best:
            best = acc; torch.save(model.state_dict(), "model.pth")
    model.load_state_dict(torch.load("model.pth", map_location=DEVICE, weights_only=True))
    t, p = predict(model, loader(test, eval_tf))     # test set used once, at the end
    print(classification_report(t, p, labels=range(4), target_names=CLASSES, digits=3))
    print(confusion_matrix(t, p, labels=range(4)))

if __name__ == "__main__":
    main()
