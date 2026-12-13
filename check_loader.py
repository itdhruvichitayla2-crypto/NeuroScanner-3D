
from data import load_split, CLASSES

train, test = load_split()

print("\nClass distribution:")

for i, name in enumerate(CLASSES):
    train_count = sum(1 for _, label in train if label == i)
    test_count = sum(1 for _, label in test if label == i)

    print(f"{name}: Training={train_count}, Testing={test_count}")
