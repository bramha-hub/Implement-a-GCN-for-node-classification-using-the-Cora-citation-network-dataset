import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score
import itertools

# Load the Cora dataset
dataset = Planetoid(root='/tmp/Cora', name='Cora')
data = dataset[0]

# GCN Model Definition
class GCN(torch.nn.Module):
    def __init__(self, hidden_channels, dropout):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(dataset.num_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, dataset.num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# Training function
def train(model, optimizer, criterion, edge_index):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, edge_index)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

# Evaluation function
@torch.no_grad()
def test(model, edge_index):
    model.eval()
    out = model(data.x, edge_index)
    pred = out.argmax(dim=1)
    
    train_acc = accuracy_score(data.y[data.train_mask].cpu(), pred[data.train_mask].cpu())
    val_acc = accuracy_score(data.y[data.val_mask].cpu(), pred[data.val_mask].cpu())
    test_acc = accuracy_score(data.y[data.test_mask].cpu(), pred[data.test_mask].cpu())
    
    return train_acc, val_acc, test_acc

# Hyperparameter search space
param_grid = {
    'dropout': [0.4, 0.5, 0.6],
    'epochs': [200, 300, 400]
}

best_val_acc = 0
best_params = None
best_model = None

# Best hyperparameters from the previous run
hidden_channels = 16
lr = 0.005
weight_decay = 0.0005

# Grid search
for params in itertools.product(*param_grid.values()):
    dropout, epochs = params
    
    gcn_model = GCN(hidden_channels=hidden_channels, dropout=dropout)
    optimizer = torch.optim.Adam(gcn_model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    
    print(f"\n--- Training with params: dropout={dropout}, epochs={epochs} ---")
    
    for epoch in range(1, epochs + 1):
        loss = train(gcn_model, optimizer, criterion, data.edge_index)
        if epoch % 100 == 0:
            train_acc, val_acc, test_acc = test(gcn_model, data.edge_index)
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}')
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = params
                best_model = gcn_model

print(f"\nBest validation accuracy: {best_val_acc:.4f}")
print(f"Best parameters: dropout={best_params[0]}, epochs={best_params[1]}")

# Final evaluation on the test set with the best model
train_acc, val_acc, test_acc = test(best_model, data.edge_index)
print("\n--- GCN Final Results with Best Hyperparameters ---")
print(f'Train Accuracy: {train_acc:.4f}')
print(f'Validation Accuracy: {val_acc:.4f}')
print(f'Test Accuracy: {test_acc:.4f}')
