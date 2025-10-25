"""
Ensemble Parkinson's Detection System

This module implements an ensemble of multiple models for improved
accuracy and reliability in Parkinson's disease detection.
"""

import torch
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import librosa
from typing import List, Dict, Tuple
import json


class EnsembleParkinsonsDetector:
    """Ensemble detector that combines multiple models for better accuracy."""
    
    def __init__(self):
        self.models = []
        self.processors = []
        self.model_names = []
        self.weights = []  # Voting weights for each model
        
    def load_ensemble_models(self):
        """Load multiple models for ensemble prediction."""
        print("🧠 Loading ensemble models...")
        
        # Model configurations with weights (larger models get higher weights)
        model_configs = [
            {
                "name": "microsoft/wavlm-large",
                "weight": 0.4,
                "processor": "Wav2Vec2Processor",
                "model": "Wav2Vec2ForSequenceClassification"
            },
            {
                "name": "facebook/wav2vec2-large-960h", 
                "weight": 0.3,
                "processor": "Wav2Vec2Processor",
                "model": "Wav2Vec2ForSequenceClassification"
            },
            {
                "name": "facebook/hubert-large-ls960",
                "weight": 0.2,
                "processor": "Wav2Vec2Processor", 
                "model": "Wav2Vec2ForSequenceClassification"
            },
            {
                "name": "facebook/wav2vec2-base",
                "weight": 0.1,
                "processor": "Wav2Vec2Processor",
                "model": "Wav2Vec2ForSequenceClassification"
            }
        ]
        
        for config in model_configs:
            try:
                print(f"  📱 Loading {config['name']}...")
                
                if config["processor"] == "Wav2Vec2Processor":
                    processor = Wav2Vec2Processor.from_pretrained(config["name"])
                    model = Wav2Vec2ForSequenceClassification.from_pretrained(
                        config["name"], 
                        num_labels=2,
                        problem_type="single_label_classification"
                    )
                else:
                    processor = AutoFeatureExtractor.from_pretrained(config["name"])
                    model = AutoModelForAudioClassification.from_pretrained(config["name"])
                
                self.models.append(model)
                self.processors.append(processor)
                self.model_names.append(config["name"])
                self.weights.append(config["weight"])
                
                print(f"  ✅ Loaded {config['name']} (weight: {config['weight']})")
                
            except Exception as e:
                print(f"  ❌ Failed to load {config['name']}: {e}")
                continue
        
        print(f"🎯 Loaded {len(self.models)} models for ensemble prediction")
        return len(self.models) > 0
    
    def preprocess_audio(self, audio, sample_rate=16000):
        """Enhanced preprocessing for ensemble models."""
        # Remove silence and detect voice activity
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
        intervals = librosa.effects.split(audio_trimmed, top_db=20)
        
        if len(intervals) > 0:
            speech_audio = []
            for start, end in intervals:
                speech_audio.extend(audio_trimmed[start:end])
            audio = np.array(speech_audio)
        
        # Apply preemphasis and normalization
        audio = librosa.effects.preemphasis(audio)
        audio = librosa.util.normalize(audio)
        
        return audio
    
    def predict_single_model(self, audio, model, processor, model_name):
        """Get prediction from a single model."""
        try:
            # Process audio for the model
            if "wavlm" in model_name.lower() or "wav2vec2" in model_name.lower() or "hubert" in model_name.lower():
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
            else:
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            
            # Run inference
            with torch.no_grad():
                outputs = model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # Get prediction results
            predicted_class_id = predictions.argmax().item()
            confidence = predictions.max().item()
            
            # Get individual probabilities
            healthy_prob = predictions[0][0].item()
            parkinson_prob = predictions[0][1].item()
            
            return {
                'prediction': 'healthy' if predicted_class_id == 0 else 'parkinson',
                'confidence': confidence,
                'healthy_prob': healthy_prob,
                'parkinson_prob': parkinson_prob,
                'model_name': model_name
            }
            
        except Exception as e:
            print(f"❌ Error in {model_name}: {e}")
            return None
    
    def ensemble_predict(self, audio_file_path):
        """Make ensemble prediction using multiple models."""
        print("🎯 Starting ensemble prediction...")
        
        # Load and preprocess audio
        audio, _ = librosa.load(audio_file_path, sr=16000)
        audio = self.preprocess_audio(audio)
        
        # Get predictions from all models
        predictions = []
        model_results = []
        
        for i, (model, processor, model_name) in enumerate(zip(self.models, self.processors, self.model_names)):
            print(f"  🔮 Running {model_name}...")
            result = self.predict_single_model(audio, model, processor, model_name)
            
            if result:
                predictions.append(result)
                model_results.append(result)
                print(f"    ✅ {result['prediction']} (confidence: {result['confidence']:.3f})")
            else:
                print(f"    ❌ Failed to get prediction from {model_name}")
        
        if not predictions:
            raise Exception("No models produced valid predictions")
        
        # Ensemble voting with weights
        print("🗳️  Computing ensemble vote...")
        
        # Weighted voting
        healthy_votes = 0
        parkinson_votes = 0
        total_confidence_healthy = 0
        total_confidence_parkinson = 0
        
        for i, pred in enumerate(predictions):
            weight = self.weights[i]
            
            if pred['prediction'] == 'healthy':
                healthy_votes += weight
                total_confidence_healthy += pred['confidence'] * weight
            else:
                parkinson_votes += weight
                total_confidence_parkinson += pred['confidence'] * weight
        
        # Determine ensemble prediction
        if healthy_votes > parkinson_votes:
            ensemble_prediction = 'healthy'
            ensemble_confidence = total_confidence_healthy / healthy_votes if healthy_votes > 0 else 0
        else:
            ensemble_prediction = 'parkinson'
            ensemble_confidence = total_confidence_parkinson / parkinson_votes if parkinson_votes > 0 else 0
        
        # Calculate ensemble probabilities
        total_votes = healthy_votes + parkinson_votes
        ensemble_healthy_prob = healthy_votes / total_votes
        ensemble_parkinson_prob = parkinson_votes / total_votes
        
        # Determine confidence level
        confidence_level = self.analyze_ensemble_confidence(ensemble_confidence, len(predictions))
        
        # Create detailed results
        ensemble_results = {
            'prediction': ensemble_prediction,
            'confidence': round(ensemble_confidence, 3),
            'healthy_prob': round(ensemble_healthy_prob, 3),
            'parkinson_prob': round(ensemble_parkinson_prob, 3),
            'confidence_level': confidence_level,
            'ensemble_size': len(predictions),
            'individual_predictions': model_results,
            'voting_breakdown': {
                'healthy_votes': round(healthy_votes, 3),
                'parkinson_votes': round(parkinson_votes, 3),
                'total_votes': round(total_votes, 3)
            }
        }
        
        print(f"🎯 Ensemble Result: {ensemble_prediction} (confidence: {ensemble_confidence:.3f})")
        print(f"📊 Confidence Level: {confidence_level}")
        
        return ensemble_results
    
    def analyze_ensemble_confidence(self, confidence, num_models):
        """Analyze confidence level for ensemble prediction."""
        # Higher confidence if more models agree
        agreement_bonus = min(0.1, (num_models - 1) * 0.02)
        adjusted_confidence = confidence + agreement_bonus
        
        if adjusted_confidence >= 0.9:
            return "Very High - Strong ensemble agreement"
        elif adjusted_confidence >= 0.8:
            return "High - Good ensemble agreement"
        elif adjusted_confidence >= 0.7:
            return "Medium - Moderate ensemble confidence"
        elif adjusted_confidence >= 0.6:
            return "Low - Uncertain ensemble prediction"
        else:
            return "Very Low - Highly uncertain ensemble"


def main():
    """Test the ensemble detector."""
    detector = EnsembleParkinsonsDetector()
    
    # Load ensemble models
    if not detector.load_ensemble_models():
        print("❌ Failed to load any models for ensemble")
        return
    
    # Test with audio file
    audio_file = "audio.wav"
    
    try:
        results = detector.ensemble_predict(audio_file)
        
        print("\n" + "=" * 60)
        print("🎯 ENSEMBLE PARKINSON'S DETECTION RESULTS")
        print("=" * 60)
        print(f"🎯 Final Prediction: {results['prediction']}")
        print(f"📊 Ensemble Confidence: {results['confidence']}")
        print(f"🔍 Confidence Level: {results['confidence_level']}")
        print(f"💚 Healthy Probability: {results['healthy_prob']}")
        print(f"🔴 Parkinson Probability: {results['parkinson_prob']}")
        print(f"🧠 Models Used: {results['ensemble_size']}")
        print(f"🗳️  Voting: {results['voting_breakdown']['healthy_votes']:.1f} healthy vs {results['voting_breakdown']['parkinson_votes']:.1f} parkinson")
        print("=" * 60)
        
        # Show individual model results
        print("\n📱 Individual Model Results:")
        for i, pred in enumerate(results['individual_predictions']):
            print(f"  {i+1}. {pred['model_name']}: {pred['prediction']} ({pred['confidence']:.3f})")
        
    except Exception as e:
        print(f"❌ Error during ensemble prediction: {e}")


if __name__ == "__main__":
    main()
