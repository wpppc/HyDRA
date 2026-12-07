
import torch
from torch.optim import AdamW
from tqdm import tqdm
import torch.nn as nn

class FedDualMixClient:
    def __init__(self, client_id, model, tokenizer, dataloader, output_dir, 
                 local_epochs=1, lr=2e-4, device="cuda", data_collator=None, 
                 dtype=torch.float32, batch_size=8, gradient_accumulation_steps=1,
                 reg_lambda=0.0, canonical_reset_gate=1.0):
        self.client_id = client_id
        self.model = model
        self.tokenizer = tokenizer
        self.dataloader = dataloader
        self.output_dir = output_dir
        self.local_epochs = local_epochs
        self.lr = lr
        self.device = device
        self.dtype = dtype
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.reg_lambda = reg_lambda
        self.canonical_reset_gate = float(canonical_reset_gate)
        if self.canonical_reset_gate == 0:
            raise ValueError("canonical_reset_gate must be non-zero")
        
        # Global anchor for regularization (Only used in Reg mode)
        self.global_anchor = None

    def load_state(self, global_state_dict):
        """
        [Critical Modification]
        1. Load "Effective Vector" (Effective Theta).
        2. Reparameterize it as gate * theta_s with a fixed non-zero gate.
        3. Preserve the communicated effective vector across canonicalizations.
        """
        effective_anchor = None
        if "combined_theta" in global_state_dict:
            effective_anchor = global_state_dict["combined_theta"]
        elif "theta_s" in global_state_dict:
            effective_anchor = global_state_dict["theta_s"]

        if effective_anchor is None:
            raise KeyError("global_state_dict must contain combined_theta or theta_s")
        self.model.adapter_global.theta_s.data.copy_(effective_anchor / self.canonical_reset_gate)
        
        if hasattr(self.model, 'gate_g'):
            nn.init.constant_(self.model.gate_g, self.canonical_reset_gate)
            
        if self.reg_lambda > 0:
            self.global_anchor = effective_anchor.detach().clone()

    def get_parameters(self):
        """
        Upload "Gate * Theta" (Effective Vector)
        """
        # Get current Global Gate value
        gate = 1.0
        if hasattr(self.model, 'gate_g'):
            gate = self.model.gate_g.detach()
            
        theta = self.model.adapter_global.theta_s.detach()
        
        # Return product
        return {
            "combined_theta": gate * theta
        }

    def train(self):
        self.model.train()
        
        # Ensure Theta and Gate are in optimizer
        # We optimize both Global and Local streams
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(params, lr=self.lr)
        optimizer.zero_grad(set_to_none=True)
        scaler = torch.cuda.amp.GradScaler()
        
        for epoch in range(self.local_epochs):
            # pbar = tqdm(self.dataloader, desc=f"Client {self.client_id}", leave=False)
            for step, batch in enumerate(self.dataloader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                with torch.amp.autocast('cuda', dtype=self.dtype):
                    outputs = self.model(**batch)
                    task_loss = outputs.loss / self.gradient_accumulation_steps
                    
                    # [Reg Core] Calculate Regularization Loss
                    total_loss = task_loss
                    if self.reg_lambda > 0 and self.global_anchor is not None:
                        # Calculate current effective vector
                        current_gate = self.model.gate_g
                        current_effective = current_gate * self.model.adapter_global.theta_s
                        
                        # Squared Euclidean distance
                        # Ensure anchor is on correct device
                        anchor = self.global_anchor.to(current_effective.device)
                        reg_loss = torch.sum((current_effective - anchor) ** 2)
                        
                        # Add to total loss
                        total_loss += (self.reg_lambda * reg_loss) / self.gradient_accumulation_steps

                scaler.scale(total_loss).backward()
                
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
