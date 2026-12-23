# Скрипт для обучения CNN на датасете CIFAR-10 с визуализацией точности.
# Python 3.13.

import ssl

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Обход ошибки SSL в Python 3.13 (CERTIFICATE_VERIFY_FAILED)
# Это временное решение для учебных целей
ssl._create_default_https_context = ssl._create_unverified_context

learning_rate = 0.005  # как в отчёте
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Загрузка CIFAR-10
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)
train_dataset = datasets.CIFAR10(
    root="./data", train=True, transform=transform, download=True
)
test_dataset = datasets.CIFAR10(
    root="./data", train=False, transform=transform, download=True
)


# 3. Свёрточная нейронная сеть
class CIFAR10CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Вход: 3 канала (RGB), размер 32x32.
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # После двух pool-слоёв: 32 -> 16 -> 8, каналов 64.
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

    def extract_features(self, x):
        """Возвращает признаки после fc1 (до выходного слоя) — для t-SNE."""
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.relu(self.fc1(x))


# Вспомогательная функция: точность классификации
def compute_accuracy(model, data_loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, pred = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    return 100 * correct / total


# ЭКСПЕРИМЕНТ 1. Зависимость точности от числа эпох
print("=== Эксперимент 1: точность от числа эпох ===")
num_epochs = 5
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = CIFAR10CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

epochs_arr, train_acc_arr, test_acc_arr = [], [], []
for epoch in range(num_epochs):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

    train_acc = compute_accuracy(model, train_loader)
    test_acc = compute_accuracy(model, test_loader)
    epochs_arr.append(epoch + 1)
    train_acc_arr.append(train_acc)
    test_acc_arr.append(test_acc)
    print(
        f"Эпоха [{epoch + 1}/{num_epochs}], "
        f"train: {train_acc:.2f}%, test: {test_acc:.2f}%"
    )

plt.figure(figsize=(8, 5))
plt.plot(epochs_arr, train_acc_arr, label="Точность на обучении")
plt.plot(epochs_arr, test_acc_arr, label="Точность на тесте")
plt.xlabel("Количество эпох")
plt.ylabel("Точность, %")
plt.title("CNN: CIFAR-10, зависимость точности от числа эпох")
plt.legend()
plt.grid(True)
plt.show()

# ЭКСПЕРИМЕНТ 2. Зависимость точности от размера батча
print("\n=== Эксперимент 2: точность от размера батча ===")
batch_sizes = [4, 8, 16]
max_processed = 50000

plt.figure(figsize=(8, 5))
for bs in batch_sizes:
    train_loader_b = DataLoader(train_dataset, batch_size=bs, shuffle=True)
    test_loader_b = DataLoader(test_dataset, batch_size=bs, shuffle=False)
    model_b = CIFAR10CNN().to(device)
    criterion_b = nn.CrossEntropyLoss()
    optimizer_b = optim.SGD(model_b.parameters(), lr=learning_rate)

    processed = 0
    checkpoints, accuracies = [], []
    model_b.train()
    for images, labels in train_loader_b:
        images, labels = images.to(device), labels.to(device)
        optimizer_b.zero_grad()
        loss = criterion_b(model_b(images), labels)
        loss.backward()
        optimizer_b.step()

        processed += images.size(0)
        if processed % 5000 == 0 or processed >= max_processed:
            acc = compute_accuracy(model_b, test_loader_b)
            checkpoints.append(processed)
            accuracies.append(acc)
        if processed >= max_processed:
            break
    plt.plot(checkpoints, accuracies, label=f"batch_size = {bs}")

plt.xlabel("Количество обработанных изображений")
plt.ylabel("Точность, %")
plt.title("CNN: CIFAR-10, зависимость точности от размера batch")
plt.legend()
plt.grid(True)
plt.show()

# ЭКСПЕРИМЕНТ 3. PCA + t-SNE визуализация признаков
print("\n=== Эксперимент 3: PCA + t-SNE ===")


def visualize_tsne(model, dataset, title, n_samples=1000):
    """Извлекает признаки, проецирует PCA (50 компонент) и t-SNE (2D)."""
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    features_list, labels_list = [], []
    count = 0
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            feats = model.extract_features(images)
            features_list.append(feats.cpu().numpy())
            labels_list.append(labels.numpy())
            count += images.size(0)
            if count >= n_samples:
                break
    X = np.vstack(features_list)[:n_samples]
    y = np.concatenate(labels_list)[:n_samples]

    # PCA до 50 компонент (понижение размерности и шумоподавление)
    pca = PCA(n_components=50)
    X_pca = pca.fit_transform(X)

    # t-SNE до 2 компонент
    tsne = TSNE(n_components=2, perplexity=50, max_iter=1000, random_state=42)
    X_tsne = tsne.fit_transform(X_pca)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap="jet", s=10)
    plt.colorbar(scatter)
    plt.xlabel("PC-1")
    plt.ylabel("PC-2")
    plt.title(title)
    plt.show()


# Обучаем модель и снимаем визуализации на промежуточных этапах.
# В отчёте использованы 2500, 10000, 25000 итераций.
model_tsne = CIFAR10CNN().to(device)
optimizer_tsne = optim.SGD(model_tsne.parameters(), lr=learning_rate)
criterion_tsne = nn.CrossEntropyLoss()
train_loader_t = DataLoader(train_dataset, batch_size=64, shuffle=True)

checkpoint_iters = [500, 1500, 3000]  # этапы для визуализации
checkpoint_idx = 0
iteration = 0

for epoch in range(10):
    model_tsne.train()
    for images, labels in train_loader_t:
        images, labels = images.to(device), labels.to(device)
        optimizer_tsne.zero_grad()
        loss = criterion_tsne(model_tsne(images), labels)
        loss.backward()
        optimizer_tsne.step()

        iteration += 1
        if (
            checkpoint_idx < len(checkpoint_iters)
            and iteration >= checkpoint_iters[checkpoint_idx]
        ):
            print(f"  t-SNE на итерации {iteration}")
            visualize_tsne(
                model_tsne, test_dataset, f"t-SNE CIFAR-10 ({iteration} итераций)"
            )
            checkpoint_idx += 1
    if checkpoint_idx >= len(checkpoint_iters):
        break

print("\nКонец!.")
