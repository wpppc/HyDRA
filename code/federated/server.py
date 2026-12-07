# federated/server.py

import torch

class FedSubspaceServer:
    def __init__(self, d_s):
        self.global_theta = torch.zeros(d_s)

    def aggregate(self, updates, sizes, update_state=True):
        """Aggregate client effective coordinates by sample-weighted averaging."""
        if not updates:
            raise ValueError("No client updates were provided.")
        if len(updates) != len(sizes):
            raise ValueError("updates and sizes must have the same length.")
        total = float(sum(sizes))
        if total <= 0:
            raise ValueError("The total client sample count must be positive.")

        result = sum(
            update["combined_theta"] * (float(size) / total)
            for update, size in zip(updates, sizes)
        )
        if update_state:
            self.global_theta = result.clone()
        return {"combined_theta": result}
