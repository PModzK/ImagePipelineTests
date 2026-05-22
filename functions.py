import torch.nn as nn
import glob
import torch.optim as optim
import os
import torch
import cv2
from torchvision import models
from torch.utils.data import Dataset
import albumentations as A

# Załadowanie pliku obrazu
def import_image(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Nie znaleziono pliku: {filepath}")

    image = cv2.imread(filepath)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

# Klasa odpowiadająca konkretnemu datasetowi obrazów, który posiada zapisany pipeline augmentacji
class TrafficSignDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    # Pobiera obraz o wskazanym indeksie i dokonuje augmentacji
    def __getitem__(self, idx):
        image = import_image(self.file_paths[idx])
        label = self.labels[idx]

        if self.transform:
            # Augmentacja za pomocą podanego pipeline-u transofmacji
            image = self.transform(image=image)["image"]

        # Konwersja do formatu PyTorch (C, H, W)
        image = torch.tensor(image).permute(2, 0, 1).float() / 255.0
        return image, label


def no_aug_pipeline():
    transform = A.Compose([
        A.Resize(224, 224)
    ])
    return transform


def use_pipeline1():
    pipeline = A.Compose([
        A.Rotate(limit=15, p=0.7),
        A.Perspective(scale=(0.05, 0.1), p=0.5),
        A.RandomResizedCrop(size=(224, 224), scale=(0.7, 0.9), p=1.0),
    ])
    return pipeline

def use_pipeline2():
    pipeline = A.Compose([
        # 1. Geometria
        A.Rotate(limit=15, p=0.7),
        A.Perspective(scale=(0.05, 0.1), p=0.5),

        # 2. Jasność i kontrast
        A.RandomBrightnessContrast(brightness_limit=(-0.15, 0.15), contrast_limit=(-0.45, 0.45), p=0.7),

        A.RandomResizedCrop(size=(224, 224), scale=(0.7, 0.9), p=1.0),
    ])
    return pipeline

def use_pipeline3():
    pipeline = A.Compose([
        # 1. Geometria
        A.Rotate(limit=15, p=0.7),
        A.Perspective(scale=(0.05, 0.1), p=0.5),

        # 2. Jasność i kontrast
        A.RandomBrightnessContrast(brightness_limit=(-0.45, 0.45), contrast_limit=(-0.45, 0.45), p=0.7),

        # 3. Szum, Rozmycie, Kompresja
        A.GaussNoise(std_range=(0.02, 0.1), p=0.4),  # Szum matrycy
        A.MotionBlur(blur_limit=(3, 7), p=0.3),  # Rozmycie w ruchu
        A.ImageCompression(quality_range=(50, 80), p=0.3),  # Artefakty JPEG

        # 4. Finalizacja
        A.RandomResizedCrop(size=(224, 224), scale=(0.7, 0.9), p=1.0),
    ])
    return pipeline

# Pobiera ścieżki do analizowanych obrazów, oraz nazwy ich klas
def get_data_paths(base_path):
    file_paths = []
    labels = []
    class_names = sorted(os.listdir(base_path))

    for idx, class_name in enumerate(class_names):
        class_dir = os.path.join(base_path, class_name)
        images = glob.glob(os.path.join(class_dir, "*.*"))
        file_paths.extend(images)
        labels.extend([idx] * len(images))

    return file_paths, labels, class_names

# tworzy model
def get_model(num_classes):
    model = models.resnet18(weights='IMAGENET1K_V1')

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    return model

# Dokouje treningu modelu przez określoną liczbę epok i dla określonego współczynnika uczenia
def train_one_experiment(loader, model, epochs=10, lr=0.001, print_results=True):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    history = {'loss': [], 'acc': []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_acc = 100 * correct / total
        history['loss'].append(running_loss / len(loader))
        history['acc'].append(epoch_acc)
        if print_results:
            print(f"Epoch {epoch + 1}: Loss: {running_loss / len(loader):.4f}, Acc: {epoch_acc:.2f}%")

    return history

# Wykonuje ewaluację poprawności decyzji modelu na zbiorze testowym
def evaluate_model(model, loader, name="Model", print_results=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100 * correct / total
    if print_results:
        print(f"Accuracy {name} na zbiorze TESTOWYM: {accuracy:.2f}%")
    return accuracy
