import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Fix pathing so it can find the 'models' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class ConnectNetTrainer:
    def __init__(self, model, lr=0.0005, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        
        # Dual-head loss functions
        self.policy_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()
        
        self.writer = SummaryWriter('logs')
        self.global_step = 0

    def train_epoch(self, dataloader, epoch):
        self.model.train()
        total_loss = 0
        loop = tqdm(dataloader, desc=f"Epoch {epoch}")
        
        for batch in loop:
            states, target_policies, target_values = [b.to(self.device) for b in batch]
            
            policy_logits, value_preds = self.model(states)
            
            p_loss = self.policy_criterion(policy_logits, target_policies)
            v_loss = self.value_criterion(value_preds, target_values)
            loss = p_loss + v_loss 
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            self.writer.add_scalar('Loss/Total', loss.item(), self.global_step)
            self.global_step += 1
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        return total_loss / len(dataloader)

def run_training(model, data_path='data/training_data.pt', epochs=100):
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}. Run data generation first.")
        return

    data = torch.load(data_path)
    dataset = TensorDataset(data['states'], data['policies'], data['values'])
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    trainer = ConnectNetTrainer(model)
    os.makedirs('checkpoints', exist_ok=True)
    
    for epoch in range(1, epochs + 1):
        avg_loss = trainer.train_epoch(loader, epoch)
        if epoch % 10 == 0 or epoch == epochs:
            torch.save(model.state_dict(), f"checkpoints/connectnet_e{epoch}.pt")
            
    trainer.writer.close()