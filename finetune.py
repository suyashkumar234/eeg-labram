"""
Fine-tune LABRAM on MM-AAD Dataset
Task 1: Cross-Subject Auditory Attention Detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import os
import argparse
from datetime import datetime
from tqdm import tqdm

# Import your LABRAM model files
# Make sure you have modeling_finetune.py in your eegs folder
from modeling_finetune import labram_base_patch200_200

from mmaad_dataset import prepare_mmaad_dataloaders


def load_pretrained_labram(pretrained_path, num_classes=2, device='cuda', freeze_layers=0):
    """
    Load LABRAM model with pretrained weights and optional layer freezing
    
    Args:
        pretrained_path: Path to pretrained checkpoint
        num_classes: Number of output classes
        device: Device to load model on
        freeze_layers: Number of transformer blocks to freeze (0-12)
                      - 0: Full fine-tuning (train all layers)
                      - 4: Freeze first 4 blocks, train last 8
                      - 8: Freeze first 8 blocks, train last 4 (recommended)
                      - 12: Linear probing only (freeze all except head)
    """
    
    print("="*60)
    print("LOADING LABRAM MODEL")
    print("="*60)
    
    # Create model with proper initialization values
    model = labram_base_patch200_200(
        num_classes=num_classes,
        drop_path_rate=0.1,
        use_mean_pooling=True,
        init_scale=0.001,
        use_rel_pos_bias=False,
        use_abs_pos_emb=True,
        qkv_bias=False,
        init_values=0.1
    )
    
    print(f" Created LABRAM-Base model")
    print(f"  Num classes: {num_classes}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    # Load pretrained weights
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"\n📥 Loading pretrained weights from: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        
        if 'model' in checkpoint:
            checkpoint_model = checkpoint['model']
        elif 'state_dict' in checkpoint:
            checkpoint_model = checkpoint['state_dict']
        else:
            checkpoint_model = checkpoint
        
        # Remove head weights (different num_classes)
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"  ⚠ Removing {k} (shape mismatch)")
                del checkpoint_model[k]
        
        # Load weights
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(f"Loaded pretrained weights")
        print(f"  Missing keys: {len(msg.missing_keys)}")
        if msg.missing_keys:
            print(f"  Missing: {msg.missing_keys}")
    else:
        print(f"⚠ No pretrained weights found at {pretrained_path}")
        print(f"  Training from scratch (not recommended!)")
    
    # Apply layer freezing
    if freeze_layers > 0:
        print(f"\n FREEZING LAYERS")
        print("="*60)
        
        # Freeze patch embedding
        for name, param in model.patch_embed.named_parameters():
            param.requires_grad = False
        print(f"Froze patch_embed")
        
        # Freeze positional embeddings
        if hasattr(model, 'pos_embed') and model.pos_embed is not None:
            model.pos_embed.requires_grad = False
            print(f"Froze pos_embed")
        
        if hasattr(model, 'time_embed') and model.time_embed is not None:
            model.time_embed.requires_grad = False
            print(f"Froze time_embed")
        
        if hasattr(model, 'cls_token') and model.cls_token is not None:
            model.cls_token.requires_grad = False
            print(f"Froze cls_token")
        
        # Freeze specified number of transformer blocks
        num_blocks = len(model.blocks)
        blocks_to_freeze = min(freeze_layers, num_blocks)
        
        for i in range(blocks_to_freeze):
            for name, param in model.blocks[i].named_parameters():
                param.requires_grad = False
        
        print(f"✓ Froze first {blocks_to_freeze}/{num_blocks} transformer blocks")
        print(f"✓ Training last {num_blocks - blocks_to_freeze} transformer blocks")
        
        # Count trainable vs total parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        print(f"\n Parameter Summary:")
        print(f"  Total parameters:     {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
        print(f"  Frozen parameters:    {frozen_params:,} ({100*frozen_params/total_params:.1f}%)")
    else:
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n Full fine-tuning: {trainable_params:,} trainable parameters")
    
    model.to(device)
    print(f"\n✓ Model moved to {device}")
    print("="*60 + "\n")
    
    return model


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, batch in enumerate(pbar):
        data = batch['data'].to(device)
        labels = batch['label'].to(device)
        input_chans = batch['input_chans']  # Already a single list now!
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(data, input_chans=input_chans)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/(batch_idx+1):.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def evaluate(model, data_loader, criterion, device, split='Val'):
    """Evaluate the model"""
    model.eval()
    
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc=f'[{split}]')
        for batch_idx, batch in enumerate(pbar):
            data = batch['data'].to(device)
            labels = batch['label'].to(device)
            input_chans = batch['input_chans']  # Already a single list now!
            
            # Forward pass
            outputs = model(data, input_chans=input_chans)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(data_loader)
    epoch_acc = 100. * correct / total
    
    # Calculate balanced accuracy
    from sklearn.metrics import balanced_accuracy_score
    balanced_acc = balanced_accuracy_score(all_labels, all_preds) * 100
    
    return epoch_loss, epoch_acc, balanced_acc


def main(args):
    """Main fine-tuning function"""
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'mmaad_labram_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}\n")
    
    # Prepare data
    print("="*60)
    print("PREPARING DATA")
    print("="*60)
    print(f"Data directory: {args.data_dir}")
    print(f"Label directory: {args.label_dir}")
    
    # Define subject splits (Task 1: Cross-Subject)
    # Total: 40 subjects (s1 to s40)
    # Split: 26 train, 4 val, 10 test
    train_subjects = list(range(1, 29))   # s1-s26
    val_subjects = list(range(29, 31))    # s27-s30
    test_subjects = []   # s31-s40
    
    print(f"\nTrain subjects ({len(train_subjects)}): {train_subjects[:3]}...{train_subjects[-3:]}")
    print(f"Val subjects ({len(val_subjects)}): {val_subjects}")
    print(f"Test subjects ({len(test_subjects)}): {test_subjects[:3]}...{test_subjects[-3:]}\n")
    
    train_loader, val_loader = prepare_mmaad_dataloaders(
        data_dir=args.data_dir,
        label_dir=args.label_dir,
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        test_subjects=test_subjects,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Load model
    model = load_pretrained_labram(
        pretrained_path=args.pretrained_path,
        num_classes=2,
        device=device,
        freeze_layers=args.freeze_layers 
    )
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer with layer-wise learning rate decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.min_lr
    )
    
    print("="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Min LR: {args.min_lr}")
    print("="*60)
    print()
    
    # Training loop
    best_val_balanced_acc = 0.0
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print('='*60)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc, val_balanced_acc = evaluate(
            model, val_loader, criterion, device, split='Val'
        )
        
        # Update scheduler
        scheduler.step()
        
        # Print results
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  Val Balanced Acc: {val_balanced_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_balanced_acc > best_val_balanced_acc:
            best_val_balanced_acc = val_balanced_acc
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_balanced_acc': val_balanced_acc,
                'train_subjects': train_subjects,
                'val_subjects': val_subjects,
                'test_subjects': test_subjects
            }, os.path.join(output_dir, 'best_model.pth'))
            
            print(f"  ✓ Saved best model (Balanced Acc: {val_balanced_acc:.2f}%)")
    
    # Final evaluation on test set
    print("\n" + "="*60)
    print("FINAL EVALUATION ON TEST SET")
    print("="*60)
    
    # Load best model
    checkpoint = torch.load(os.path.join(output_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # test_loss, test_acc, test_balanced_acc = evaluate(
    #     model, test_loader, criterion, device, split='Test'
    # )
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print('='*60)
    # print(f"Test Loss: {test_loss:.4f}")
    # print(f"Test Accuracy: {test_acc:.2f}%")
    # print(f"Test Balanced Accuracy: {test_balanced_acc:.2f}%")
    print(f"Best Val Balanced Accuracy: {best_val_balanced_acc:.2f}%")
    print('='*60)
    
    # Save results
    with open(os.path.join(output_dir, 'results.txt'), 'w') as f:
        # f.write(f"Test Accuracy: {test_acc:.2f}%\n")
        # f.write(f"Test Balanced Accuracy: {test_balanced_acc:.2f}%\n")
        f.write(f"Best Val Balanced Accuracy: {best_val_balanced_acc:.2f}%\n")
    
    print(f"\n✓ Results saved to {output_dir}/results.txt")
    print(f"✓ Best model saved to {output_dir}/best_model.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tune LABRAM on MM-AAD')
    
    # Data
    parser.add_argument('--data_dir', type=str, 
                       default=r'D:\Suyash\EEG_Audio_Visual\preprocessed\data',
                       help='Directory with .npy data files')
    parser.add_argument('--label_dir', type=str,
                       default=r'D:\Suyash\EEG_Audio_Visual\preprocessed\label',
                       help='Directory with .npy label files')
    
    # Model
    parser.add_argument('--pretrained_path', type=str, 
                       default=r'D:\Suyash\eegs\checkpoints\labram-base.pth',
                       help='Path to pretrained LABRAM checkpoint')
    parser.add_argument('--freeze_layers', type=int, default=8,
                       help='Number of transformer blocks to freeze (0-12). '
                            '0=full finetune, 8=freeze first 8 (recommended), 12=linear probe')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)  # Changed from 5e-4
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    
    # Others
    parser.add_argument('--output_dir', type=str, default=r'D:\Suyash\eegs\output')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    main(args)