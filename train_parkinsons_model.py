"""
Comprehensive Training Pipeline for Parkinson's Detection Model

This script trains a model specifically on Parkinson's data with proper
validation, testing, and performance monitoring.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Wav2Vec2Processor, 
    Wav2Vec2ForSequenceClassification,
    TrainingArguments, 
    Trainer,
    EarlyStoppingCallback
)
import librosa
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import pandas as pd


class ParkinsonsDataset(Dataset):
    """Dataset class for Parkinson's detection training."""
    
    def __init__(self, audio_files: List[str], labels: List[int], processor, max_length: int = 16000):
        self.audio_files = audio_files
        self.labels = labels
        self.processor = processor
        self.max_length = max_length
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        # Load and preprocess audio
        audio_path = self.audio_files[idx]
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Apply Parkinson's-specific preprocessing
        audio = self.preprocess_audio(audio)
        
        # Process with model processor
        inputs = self.processor(
            audio, 
            sampling_rate=16000, 
            return_tensors="pt", 
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        
        return {
            'input_values': inputs.input_values.squeeze(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }
    
    def preprocess_audio(self, audio):
        """Apply Parkinson's-specific preprocessing."""
        # Remove silence
        audio, _ = librosa.effects.trim(audio, top_db=20)
        
        # Voice activity detection
        intervals = librosa.effects.split(audio, top_db=20)
        if len(intervals) > 0:
            speech_audio = []
            for start, end in intervals:
                speech_audio.extend(audio[start:end])
            audio = np.array(speech_audio)
        
        # Apply preemphasis
        audio = librosa.effects.preemphasis(audio)
        
        # Normalize
        audio = librosa.util.normalize(audio)
        
        return audio


class ParkinsonsTrainer:
    """Comprehensive trainer for Parkinson's detection model."""
    
    def __init__(self, model_name="facebook/wav2vec2-base"):
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.trainer = None
        
    def load_model(self):
        """Load the base model and processor."""
        print(f"📱 Loading model: {self.model_name}")
        
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(
            self.model_name, 
            num_labels=2,
            problem_type="single_label_classification"
        )
        
        print("✅ Model loaded successfully")
    
    def prepare_data(self, data_dir: str = "training_data") -> Tuple[List[str], List[int]]:
        """Prepare training data from directory structure."""
        print(f"📊 Preparing data from {data_dir}...")
        
        audio_files = []
        labels = []
        
        # Expected directory structure:
        # training_data/
        #   ├── healthy/
        #   │   ├── healthy_1.wav
        #   │   ├── healthy_2.wav
        #   │   └── ...
        #   └── parkinson/
        #       ├── parkinson_1.wav
        #       ├── parkinson_2.wav
        #       └── ...
        
        if not os.path.exists(data_dir):
            print(f"❌ Data directory {data_dir} not found. Creating example structure...")
            self.create_example_data_structure(data_dir)
            return [], []
        
        # Load healthy samples
        healthy_dir = os.path.join(data_dir, "healthy")
        if os.path.exists(healthy_dir):
            for filename in os.listdir(healthy_dir):
                if filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac')):
                    audio_files.append(os.path.join(healthy_dir, filename))
                    labels.append(0)  # 0 = healthy
                    print(f"  ✅ Added healthy sample: {filename}")
        
        # Load Parkinson's samples
        parkinson_dir = os.path.join(data_dir, "parkinson")
        if os.path.exists(parkinson_dir):
            for filename in os.listdir(parkinson_dir):
                if filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac')):
                    audio_files.append(os.path.join(parkinson_dir, filename))
                    labels.append(1)  # 1 = parkinson
                    print(f"  ✅ Added Parkinson's sample: {filename}")
        
        print(f"📊 Total samples: {len(audio_files)}")
        print(f"  💚 Healthy: {labels.count(0)}")
        print(f"  🔴 Parkinson's: {labels.count(1)}")
        
        return audio_files, labels
    
    def create_example_data_structure(self, data_dir: str):
        """Create example data structure for training."""
        print("📁 Creating example data structure...")
        
        # Create directories
        os.makedirs(os.path.join(data_dir, "healthy"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "parkinson"), exist_ok=True)
        
        # Copy existing files to appropriate directories
        existing_files = ["healthy_1.wav", "healthy_2.wav", "audio.wav"]
        
        for filename in existing_files:
            if os.path.exists(filename):
                if "healthy" in filename:
                    dest = os.path.join(data_dir, "healthy", filename)
                else:
                    dest = os.path.join(data_dir, "parkinson", filename)
                
                # Copy file
                import shutil
                shutil.copy2(filename, dest)
                print(f"  📁 Copied {filename} to {dest}")
        
        print(f"📁 Example structure created in {data_dir}")
        print("💡 Add more audio files to the appropriate directories and run again")
    
    def split_data(self, audio_files: List[str], labels: List[int], 
                   test_size: float = 0.2, val_size: float = 0.1) -> Dict:
        """Split data into train, validation, and test sets."""
        print("🔄 Splitting data into train/validation/test sets...")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            audio_files, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        print(f"📊 Data split:")
        print(f"  🎯 Training: {len(X_train)} samples")
        print(f"  🔍 Validation: {len(X_val)} samples")
        print(f"  🧪 Testing: {len(X_test)} samples")
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
    
    def create_datasets(self, data_splits: Dict) -> Dict:
        """Create PyTorch datasets."""
        print("📦 Creating PyTorch datasets...")
        
        datasets = {}
        
        for split_name, (audio_files, labels) in data_splits.items():
            dataset = ParkinsonsDataset(audio_files, labels, self.processor)
            datasets[split_name] = dataset
            print(f"  ✅ {split_name.capitalize()} dataset: {len(dataset)} samples")
        
        return datasets
    
    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def train_model(self, datasets: Dict, output_dir: str = "./parkinsons_trained"):
        """Train the model with comprehensive monitoring."""
        print("🚀 Starting model training...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            num_train_epochs=20,
            learning_rate=5e-5,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=3,
            report_to=None,  # Disable wandb
        )
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=datasets['train'],
            eval_dataset=datasets['val'],
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train the model
        print("🔥 Training started...")
        training_result = self.trainer.train()
        
        # Save the trained model
        self.trainer.save_model(output_dir)
        self.processor.save_pretrained(output_dir)
        
        print(f"✅ Training complete! Model saved to {output_dir}")
        
        return training_result
    
    def evaluate_model(self, datasets: Dict) -> Dict:
        """Evaluate the trained model."""
        print("📊 Evaluating trained model...")
        
        # Evaluate on test set
        test_results = self.trainer.evaluate(eval_dataset=datasets['test'])
        
        print("📈 Test Results:")
        for key, value in test_results.items():
            if not key.startswith('_'):
                print(f"  {key}: {value:.4f}")
        
        # Get predictions for confusion matrix
        predictions = self.trainer.predict(datasets['test'])
        pred_labels = np.argmax(predictions.predictions, axis=1)
        true_labels = predictions.label_ids
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, pred_labels)
        print(f"\n📊 Confusion Matrix:")
        print(f"  True Negatives: {cm[0,0]}")
        print(f"  False Positives: {cm[0,1]}")
        print(f"  False Negatives: {cm[1,0]}")
        print(f"  True Positives: {cm[1,1]}")
        
        return test_results
    
    def plot_training_history(self, output_dir: str = "./parkinsons_trained"):
        """Plot training history."""
        try:
            import matplotlib.pyplot as plt
            
            # Load training history
            log_file = os.path.join(output_dir, "logs", "trainer_state.json")
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    history = json.load(f)
                
                # Extract metrics
                steps = [entry['step'] for entry in history['log_history'] if 'eval_f1' in entry]
                train_loss = [entry['train_loss'] for entry in history['log_history'] if 'train_loss' in entry]
                eval_f1 = [entry['eval_f1'] for entry in history['log_history'] if 'eval_f1' in entry]
                
                # Plot
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                
                ax1.plot(train_loss)
                ax1.set_title('Training Loss')
                ax1.set_xlabel('Steps')
                ax1.set_ylabel('Loss')
                
                ax2.plot(steps, eval_f1)
                ax2.set_title('Validation F1 Score')
                ax2.set_xlabel('Steps')
                ax2.set_ylabel('F1 Score')
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'training_history.png'))
                print(f"📊 Training history saved to {output_dir}/training_history.png")
                
        except Exception as e:
            print(f"⚠️  Could not plot training history: {e}")


def main():
    """Main training pipeline."""
    print("🧠 Starting Parkinson's Detection Model Training")
    print("=" * 60)
    
    # Create trainer
    trainer = ParkinsonsTrainer()
    
    # Load model
    trainer.load_model()
    
    # Prepare data
    audio_files, labels = trainer.prepare_data()
    
    if len(audio_files) == 0:
        print("❌ No training data found. Please add audio files to training_data/ directory.")
        return
    
    # Split data
    data_splits = trainer.split_data(audio_files, labels)
    
    # Create datasets
    datasets = trainer.create_datasets(data_splits)
    
    # Train model
    training_result = trainer.train_model(datasets)
    
    # Evaluate model
    evaluation_results = trainer.evaluate_model(datasets)
    
    # Plot training history
    trainer.plot_training_history()
    
    print("\n🎉 Training pipeline complete!")
    print("💡 To use the trained model, update detect_parkinsons.py to load from './parkinsons_trained'")


if __name__ == "__main__":
    main()
