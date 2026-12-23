# Скрипт для обучения полносвязной нейронной сети на датасете KMNIST
# и визуализации процесса обучения (точность от эпох и от размера батча).
# Требуется Python 3.13.

import ssl

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToPILImage

ssl._create_default_https_context = ssl._create_unverified_context

batch_size = 64  # размер батча по умолчанию
num_epochs = 7  # число эпох обучения
learning_rate = 0.001  # скорость обучения для SGD


# KMNIST — стандартный датасет torchvision, одноканальные изображения 28x28, 10 классов.
# transform: перевод в тензор и нормализация к диапазону [-1, 1].
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)

train_dataset = datasets.KMNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = datasets.KMNIST(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

# Отображение одного примера из обучающей выборки
example = -train_loader.dataset[0][0]  # инверсия для наглядности
to_pil = ToPILImage(mode="L")
pil_image = to_pil(example)
plt.imshow(pil_image, cmap="gray")
plt.axis("off")
plt.title("Пример изображения из KMNIST")
plt.show()


# Определение модели (полносвязная сеть)
class KMNISTModel(nn.Module):
    def __init__(self, activation_func=nn.ReLU):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)  # вход: 784 признака
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)  # 10 классов в KMNIST
        self.activation_func = activation_func()

    def forward(self, x):
        x = x.view(-1, 28 * 28)  # разворачиваем изображение в вектор
        x = self.activation_func(self.fc1(x))
        x = self.activation_func(self.fc2(x))
        x = self.fc3(x)
        return x


def compute_accuracy(model, data_loader):
    """Возвращает долю правильных ответов (accuracy) в процентах."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


# Обучение и построение графика зависимости точности от эпох
model = KMNISTModel(activation_func=nn.ReLU)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

epochs_arr = []
train_acc_arr = []
test_acc_arr = []

for epoch in range(num_epochs):
    epochs_arr.append(epoch + 1)

    # обучение одной эпохи
    model.train()
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # оценка точности после эпохи
    train_acc = compute_accuracy(model, train_loader)
    test_acc = compute_accuracy(model, test_loader)
    train_acc_arr.append(train_acc)
    test_acc_arr.append(test_acc)

    print(
        f"Эпоха [{epoch + 1}/{num_epochs}], "
        f"Точность на обучении: {train_acc:.2f}%, "
        f"Точность на тесте: {test_acc:.2f}%"
    )

# График зависимости точности от числа эпох
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epochs_arr, train_acc_arr, label="Точность на обучении")
ax.plot(epochs_arr, test_acc_arr, label="Точность на тесте")
ax.set_xlabel("Эпоха")
ax.set_ylabel("Точность, %")
ax.set_title("Зависимость точности от числа эпох (KMNIST)")
ax.legend()
ax.grid(True)
plt.show()

# Эксперимент с разными размерами батча (1 эпоха) и построение графика
batch_arr = []
train_acc_arr = []
test_acc_arr = []

num_epochs_batch = 1  # для каждого размера батча обучаем 1 эпоху

for batch in range(32, 500, 32):  # размеры батчей: 32, 64, 96, ... 480
    batch_arr.append(batch)

    # Пересоздаём загрузчики с новым размером батча
    train_loader_b = DataLoader(dataset=train_dataset, batch_size=batch, shuffle=True)
    test_loader_b = DataLoader(dataset=test_dataset, batch_size=batch, shuffle=True)

    # Новая модель и оптимизатор для чистоты эксперимента
    model_b = KMNISTModel(activation_func=nn.ReLU)
    criterion_b = nn.CrossEntropyLoss()
    optimizer_b = optim.SGD(model_b.parameters(), lr=learning_rate)

    print(f"\nОбучение с размером батча: {batch}")

    for epoch in range(num_epochs_batch):
        model_b.train()
        for images, labels in train_loader_b:
            optimizer_b.zero_grad()
            outputs = model_b(images)
            loss = criterion_b(outputs, labels)
            loss.backward()
            optimizer_b.step()

    # Оценка точности после обучения
    train_acc_b = compute_accuracy(model_b, train_loader_b)
    test_acc_b = compute_accuracy(model_b, test_loader_b)
    train_acc_arr.append(train_acc_b)
    test_acc_arr.append(test_acc_b)

    print(
        f"Точность на обучении: {train_acc_b:.2f}%, "
        f"Точность на тесте: {test_acc_b:.2f}%"
    )

# График зависимости точности от размера батча
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(batch_arr, train_acc_arr, label="Точность на обучении")
ax.plot(batch_arr, test_acc_arr, label="Точность на тесте")
ax.set_xlabel("Размер батча")
ax.set_ylabel("Точность, %")
ax.set_title("Зависимость точности от размера батча (KMNIST)")
ax.legend()
ax.grid(True)
plt.show()
