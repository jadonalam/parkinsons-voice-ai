"""
Fine-tuning script for Parkinson's disease detection model.

This script fine-tunes a pre-trained model on Parkinson's-specific datasets
to improve accuracy and reduce false positives.
"""

import torch
import torch.nn as nn
from transformers import (
    Wav2Vec2Processor, 
    Wav2Vec2ForSequenceClassification,
    TrainingArguments, 
    Trainer
)
from datasets import Dataset, Audio
import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import json


class ParkinsonsDataset:
    """Dataset class for Parkinson's detection training."""
    
    def __init__(self, audio_files, labels, processor, max_length=16000):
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


def create_training_data():
    """Create training data from available audio files."""
    print("📊 Creating training dataset...")
    
    # Define your audio files and labels
    # You'll need to organize your data like this:
    training_data = {
        'healthy': ['healthy_1.wav', 'healthy_2.wav'],  # Add more healthy samples
        'parkinson': ['audio.wav']  # Add more Parkinson's samples
    }
    
    audio_files = []
    labels = []
    
    for label, files in training_data.items():
        for file in files:
            if os.path.exists(file):
                audio_files.append(file)
                labels.append(0 if label == 'healthy' else 1)
                print(f"  ✅ Added {file} as {label}")
            else:
                print(f"  ❌ File not found: {file}")
    
    return audio_files, labels


def compute_metrics(eval_pred):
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


def fine_tune_model():
    """Fine-tune the model on Parkinson's data."""
    print("🧠 Starting model fine-tuning for Parkinson's detection...")
    
    # Load model and processor
    model_name = "facebook/wav2vec2-base"  # Start with base model for faster training
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=2,
        problem_type="single_label_classification"
    )
    
    # Create training data
    audio_files, labels = create_training_data()
    
    if len(audio_files) < 4:
        print("❌ Not enough training data. Need at least 4 samples.")
        print("💡 Add more audio files to the training_data dictionary.")
        return None
    
    # Split data
    train_files, val_files, train_labels, val_labels = train_test_split(
        audio_files, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Create datasets
    train_dataset = ParkinsonsDataset(train_files, train_labels, processor)
    val_dataset = ParkinsonsDataset(val_files, val_labels, processor)
    
    print(f"📊 Training samples: {len(train_dataset)}")
    print(f"📊 Validation samples: {len(val_dataset)}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./parkinsons_finetuned",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=10,
        learning_rate=5e-5,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train the model
    print("🚀 Starting training...")
    trainer.train()
    
    # Save the fine-tuned model
    trainer.save_model("./parkinsons_finetuned")
    processor.save_pretrained("./parkinsons_finetuned")
    
    print("✅ Fine-tuning complete! Model saved to ./parkinsons_finetuned")
    
    return trainer, processor


def evaluate_model(trainer, processor):
    """Evaluate the fine-tuned model."""
    print("📊 Evaluating fine-tuned model...")
    
    # Get evaluation results
    eval_results = trainer.evaluate()
    
    print("📈 Evaluation Results:")
    for key, value in eval_results.items():
        print(f"  {key}: {value:.4f}")
    
    return eval_results


if __name__ == "__main__":
    # Fine-tune the model
    trainer, processor = fine_tune_model()
    
    if trainer:
        # Evaluate the model
        eval_results = evaluate_model(trainer, processor)
        
        print("\n🎯 Fine-tuning complete!")
        print("💡 To use the fine-tuned model, update detect_parkinsons.py to load from './parkinsons_finetuned'")
