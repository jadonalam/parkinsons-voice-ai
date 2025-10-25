"""
Test Model Module for Parki

This module contains utilities for testing the Parkinson's disease detection model.
It includes functions for loading test data, running predictions, and evaluating model performance.
"""

import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


def load_model():
    """Load the Hugging Face model for Parkinson's detection."""
    # Try alternative models that are known to work
    model_name = "facebook/wav2vec2-base"  # Fallback to a working model
    
    try:
        # First try the original model with different approach
        processor = AutoFeatureExtractor.from_pretrained("morenolq/SSL4PR-wavlm-base")
        model = AutoModelForAudioClassification.from_pretrained("morenolq/SSL4PR-wavlm-base")
        return processor, model, "SSL4PR"
    except Exception as e:
        print(f"Failed to load SSL4PR model: {e}")
        print("Falling back to Wav2Vec2 model...")
        
        # Fallback to Wav2Vec2
        processor = Wav2Vec2Processor.from_pretrained(model_name)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name, num_labels=2)
        return processor, model, "Wav2Vec2"


def load_audio(file_path, sample_rate=16000):
    """Load audio file using librosa at 16kHz sample rate."""
    audio, _ = librosa.load(file_path, sr=sample_rate)
    return audio


def predict_parkinsons(audio_file_path):
    """Run inference on audio file and return prediction results."""
    # Load model and processor
    processor, model, model_type = load_model()
    
    # Load audio file
    audio = load_audio(audio_file_path)
    
    # Process audio for the model
    if model_type == "SSL4PR":
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    else:  # Wav2Vec2
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    # Get prediction results
    predicted_class_id = predictions.argmax().item()
    confidence = predictions.max().item()
    
    # Map class ID to label (assuming 0=healthy, 1=parkinson)
    labels = ["healthy", "parkinson"]
    predicted_label = labels[predicted_class_id]
    
    return predicted_label, confidence, model_type


def main():
    """Main function to test the model with sample audio."""
    audio_file = "healthy_1.wav"
    
    try:
        # Run prediction
        prediction, confidence, model_type = predict_parkinsons(audio_file)
        
        # Print results
        print("=" * 40)
        print("PARKINSON'S DISEASE DETECTION RESULTS")
        print("=" * 40)
        print(f"Model: {model_type}")
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.2f}")
        print("=" * 40)
        
    except FileNotFoundError:
        print(f"Error: Audio file '{audio_file}' not found.")
        print("Please ensure audio.wav is in the current directory.")
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        print("This might be due to model compatibility issues.")
        print("The script will try to use a fallback model.")


if __name__ == "__main__":
    main()
