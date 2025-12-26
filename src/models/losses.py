import torch
import torch.nn.functional as F

def masked_mse_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MSE loss that ignores NaNs in targets."""
    mask = ~torch.isnan(targets)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=preds.device, requires_grad=True)
    valid_preds = preds[mask]
    valid_targets = targets[mask]
    return F.mse_loss(valid_preds, valid_targets)

def masked_huber_loss(preds: torch.Tensor, targets: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Huber loss that ignores NaNs in targets."""
    mask = ~torch.isnan(targets)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=preds.device, requires_grad=True)
    valid_preds = preds[mask]
    valid_targets = targets[mask]
    return F.huber_loss(valid_preds, valid_targets, reduction='mean', delta=delta)

def masked_mae_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MAE loss that ignores NaNs in targets."""
    mask = ~torch.isnan(targets)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=preds.device, requires_grad=True)
    valid_preds = preds[mask]
    valid_targets = targets[mask]
    return F.l1_loss(valid_preds, valid_targets)

def balanced_masked_huber_loss(preds: torch.Tensor, targets: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """
    Computes loss per-task first, then averages across tasks.
    Prevents frequent tasks (e.g., LogD) from drowning out sparse tasks (e.g., Clearance).
    """
    num_tasks = preds.shape[1]
    total_loss = 0.0
    valid_tasks = 0
    
    for i in range(num_tasks):
        task_pred = preds[:, i]
        task_target = targets[:, i]
        
        # Mask for this specific task
        mask = ~torch.isnan(task_target)
        
        if mask.sum() > 0:
            # Compute loss for this task alone
            task_loss = F.huber_loss(
                task_pred[mask], 
                task_target[mask], 
                reduction='mean', 
                delta=delta
            )
            total_loss += task_loss
            valid_tasks += 1
            
    # Avoid division by zero if an entire batch has NO valid data for any task
    if valid_tasks == 0:
        return torch.tensor(0.0, device=preds.device, requires_grad=True)
        
    return total_loss / valid_tasks