# within 80 lines
import torch
from torch import nn
import torch.nn.functional as F
import tqdm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # mnist mean and std (why normalise? to speed up convergence during training and avoid getting stuck in local minima)
])
train_dataset = datasets.MNIST(root='./data/', train=True, download=False, transform=transform)
test_dataset = datasets.MNIST(root='./data/', train=False, download=False, transform=transform)
batch_size = 64
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
torch.manual_seed(42) # for reproducibility

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.net(x)

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
model = MLP()
model.to(device)
loss_fn = nn.CrossEntropyLoss()
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

def train(dataloader, optimizer, loss_fn, epochs=10, model=model):
    model.train() # necessary to put the model in training mode
    for epoch in range(epochs):
        total_loss, batch = 0, 0
        for batch_no, (inp, target) in enumerate(tqdm.tqdm(dataloader) ):

            inp = inp.to(device)
            target = target.to(device)
            optimiser.zero_grad()
            pred = model(inp)
            loss = loss_fn(pred, target)
            loss.backward()
            optimiser.step()
            total_loss += loss.item()
            batch += 1  

        if (batch_no + 1) % 10 == 0:
            avg_loss = total_loss / batch
            print(f'Epoch {epoch + 1}/{epochs}, Batch {batch_no + 1}/{len(dataloader)}, Loss: {avg_loss:.4f}')

train(train_dataloader, optimiser, loss_fn, epochs=50, model=model)

def evaluate(dataloader, model):
    model.eval() # set to evaluation mode 
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    print(f"Test accuracy: {correct / total:.4f}")

evaluate(test_dataloader, model)

def inference():
    model.eval()
    with torch.no_grad():
        sample_idx = 0
        sample_img, sample_label = test_dataset[sample_idx]
        sample_img = sample_img.to(device)
        print(f"Actual label: {sample_label}")
        sample_img_reshaped = sample_img.unsqueeze(0) # add batch dimension
        pred_logits = model(sample_img_reshaped)
        predicted_label = pred_logits.argmax(dim=1)
        print(f"Predicted label: {predicted_label}")
inference()