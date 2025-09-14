import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score
import argparse

# Set random seed for reproducibility
def set_seed(seed):
    torch.manual_seed(seed)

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

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    # Load the Cora dataset
    dataset = Planetoid(root='/tmp/Cora', name='Cora')
    data = dataset[0]
    
    # Best hyperparameters
    hidden_channels = 16
    lr = 0.005
    weight_decay = 0.0005
    dropout = 0.5
    epochs = 300
    
    gcn_model = GCN(hidden_channels=hidden_channels, dropout=dropout)
    optimizer = torch.optim.Adam(gcn_model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    
    print(f"\n--- Training with seed: {args.seed} ---")
    
    for epoch in range(1, epochs + 1):
        loss = train(gcn_model, optimizer, criterion, data.edge_index)
    
    # Final evaluation on the test set
    train_acc, val_acc, test_acc = test(gcn_model, data.edge_index)
    print("\n--- GCN Final Results ---")
    print(f'Train Accuracy: {train_acc:.4f}')
    print(f'Validation Accuracy: {val_acc:.4f}')
    print(f'Test Accuracy: {test_acc:.4f}')