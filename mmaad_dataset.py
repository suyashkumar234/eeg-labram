"""
MM-AAD Dataset for LABRAM Fine-tuning
32 Channels as shown in the channel layout diagram
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from scipy import signal
import os


MMAAD_CHANNELS = [
    'FP1', 'FP2',
    'F7', 'F3', 'FZ', 'F4', 'F8',
    'FT7', 'FC3', 'FCZ', 'FC4', 'FT8',
    'T3', 'C3', 'CZ', 'C4', 'T4',
    'TP7', 'CP3', 'CPZ', 'CP4', 'TP8',
    'T5', 'P3', 'PZ', 'P4', 'T6',
    'O1', 'OZ', 'O2',
    'A1', 'A2'
]

# Standard 10-20 system 
STANDARD_1020 = [
    'FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8',
    'FT7', 'FC3', 'FCZ', 'FC4', 'FT8',
    'T3', 'C3', 'CZ', 'C4', 'T4',
    'TP7', 'CP3', 'CPZ', 'CP4', 'TP8',
    'T5', 'P3', 'PZ', 'P4', 'T6',
    'O1', 'OZ', 'O2',
    'A1', 'A2', 'T7', 'T8', 'P7', 'P8',
    'AFZ', 'FPZ', 'POZ', 'M1', 'M2'
]


class MMADDataset(Dataset):
    """
    Task: Binary classification - Left (0) vs Right (1) speaker attention
    """
    def __init__(self, subject_files, ch_names, standard_1020,
                 sampling_rate=128, target_rate=200):
        """
        Args:
            subject_files: List of tuples (data_path, label_path) for each subject
            ch_names: List of 32 channel names
            standard_1020: Standard 10-20 channel list
            sampling_rate: Original sampling rate (128 Hz)
            target_rate: LABRAM expects 200 Hz
        """
        self.sampling_rate = sampling_rate # our 128 hz data 
        self.target_rate = target_rate # labram's 200 hz data 
        self.ch_names = ch_names
    
        
        # Calculate input_chans mapping for LABRAM
        self.input_chans = self._get_input_chans(ch_names, standard_1020) # channel mapping 
        
        # Load all data
        print(f"Loading MM-AAD dataset from {len(subject_files)} subjects...")
        all_data = []
        all_labels = []
        
        for data_path, label_path in subject_files:
            if os.path.exists(data_path) and os.path.exists(label_path):
                data = np.load(data_path)  # Shape: (n_samples, 32, 128)
                labels = np.load(label_path)  # Shape: (n_samples,)
                all_data.append(data)
                all_labels.append(labels)
                print(f"Loaded {os.path.basename(data_path)}: {data.shape}")
            else:
                print(f"File not found: {data_path}")
        
        if len(all_data) == 0:
            raise ValueError("No data files found!")
        
        self.data = np.concatenate(all_data, axis=0)
        self.labels = np.concatenate(all_labels, axis=0).flatten()
        
        print(f"Total samples: {len(self.labels)}")
        print(f"Data shape: {self.data.shape}")
        print(f"Labels: {np.unique(self.labels)} - Distribution: {np.bincount(self.labels.astype(int))}")
        
    def _get_input_chans(self, ch_names, standard_1020): # mapping 
        """Create input_chans mapping for LABRAM"""
        input_chans = [0]  # CLS token
        for ch_name in ch_names:
            if ch_name in standard_1020:
                idx = standard_1020.index(ch_name) + 1
                input_chans.append(idx)
            else:
                raise ValueError(f"Channel {ch_name} not in standard 10-20!")
        print(f"Input channels: {input_chans}")
        return input_chans
  
    
    def _resample(self, data): # resampling to match labram 
        """Resample from 128 Hz to 200 Hz"""
        n_channels, n_samples = data.shape
        new_length = int(n_samples * self.target_rate / self.sampling_rate)
        
        resampled = np.zeros((n_channels, new_length))
        for ch in range(n_channels):
            resampled[ch] = signal.resample(data[ch], new_length)
        
        return resampled
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
    # Get data: Original shape is (128, 32) = (timepoints, channels)
    # We need (32, 128) = (channels, timepoints)
        eeg_data = self.data[idx].astype(np.float32)
    
    # Transpose to get (channels, timepoints)
        eeg_data = eeg_data.T  # (128, 32) -> (32, 128)
    
        label = int(self.labels[idx])
    
    # Resample to 200 Hz: (32, 200)
        if self.sampling_rate != self.target_rate:
            eeg_data = self._resample(eeg_data)
    
    # LABRAM expects: (channels, num_patches, patch_size)
    # With patch_size=200 (1 second), we have 1 patch
    # Reshape: (32, 200) -> (32, 1, 200)
        eeg_data = eeg_data.reshape(32, 1, 200)
    
        return {
        'data': torch.FloatTensor(eeg_data),
        'label': torch.LongTensor([label])[0],
        'input_chans': self.input_chans
    }

def collate_fn(batch):
    """
    Custom collate function to properly batch input_chans
    """
    data = torch.stack([item['data'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    
    # All samples have same input_chans, so just take the first one
    input_chans = batch[0]['input_chans']
    
    return {
        'data': data,
        'label': labels,
        'input_chans': input_chans
    }

def prepare_mmaad_dataloaders(data_dir, label_dir, 
                               train_subjects, val_subjects, test_subjects,
                               batch_size=128, num_workers=4):
    """
    Prepare dataloaders for MM-AAD
    """
    
    def get_file_tuples(subjects):
        files = []
        for subj_id in subjects:
            data_file = os.path.join(data_dir, f's{subj_id}.npy')
            label_file = os.path.join(label_dir, f's{subj_id}.npy')
            files.append((data_file, label_file))
        return files
    
    # Get file lists
    train_files = get_file_tuples(train_subjects)
    val_files = get_file_tuples(val_subjects)
    test_files = get_file_tuples(test_subjects) if test_subjects else []
    
    # Create datasets
    print("="*60)
    print("CREATING TRAINING DATASET")
    print("="*60)
    train_dataset = MMADDataset(
        train_files, MMAAD_CHANNELS, STANDARD_1020,
        
    )
    
    print("\n" + "="*60)
    print("CREATING VALIDATION DATASET")
    print("="*60)
    val_dataset = MMADDataset(
        val_files, MMAAD_CHANNELS, STANDARD_1020,
    )
    
    if test_files:
        print("\n" + "="*60)
        print("CREATING TEST DATASET")
        print("="*60)
        test_dataset = MMADDataset(
            test_files, MMAAD_CHANNELS, STANDARD_1020,
            augment=False
        )
    else:
        test_dataset = None
        print("\n No test subjects provided - test set will be evaluated later")
    
    # Create dataloaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn  
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn  
    )
    
    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=batch_size,
    #     shuffle=False,
    #     num_workers=num_workers,
    #     pin_memory=True,
    #     drop_last=False,
    #     collate_fn=collate_fn  # Add this!
    # ) if test_dataset else None
    
    return train_loader, val_loader #, test_loader