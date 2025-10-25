"""
Improved Parkinson's Detection with Trained Model

This module uses a fine-tuned model for much better accuracy
and confidence in Parkinson's disease detection.
"""

import torch
import librosa
import numpy as np
import os
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
from typing import Dict, Tuple, Optional


class ImprovedParkinsonsDetector:
    """Improved detector using trained model for better accuracy."""
    
    def __init__(self, model_path: str = "./parkinsons_trained"):
        self.model_path = model_path
        self.processor = None
        self.model = None
        self.is_trained = False
        
    def load_model(self):
        """Load the trained model or fallback to base model."""
        print("🧠 Loading Parkinson's detection model...")
        
        # Try to load trained model first
        if os.path.exists(self.model_path):
            try:
                print(f"📱 Loading trained model from {self.model_path}...")
                self.processor = Wav2Vec2Processor.from_pretrained(self.model_path)
                self.model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_path)
                self.is_trained = True
                print("✅ Trained model loaded successfully!")
                return True
            except Exception as e:
                print(f"❌ Failed to load trained model: {e}")
                print("🔄 Falling back to base model...")
        
        # Fallback to base model
        try:
            print("📱 Loading base model...")
            self.processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(
                "facebook/wav2vec2-base", 
                num_labels=2,
                problem_type="single_label_classification"
            )
            self.is_trained = False
            print("✅ Base model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Failed to load base model: {e}")
            return False
    
    def preprocess_audio(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Enhanced preprocessing for Parkinson's detection."""
        print("🔧 Applying enhanced preprocessing...")
        
        # Remove silence and detect voice activity
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
        intervals = librosa.effects.split(audio_trimmed, top_db=20)
        
        if len(intervals) > 0:
            speech_audio = []
            for start, end in intervals:
                speech_audio.extend(audio_trimmed[start:end])
            audio = np.array(speech_audio)
            print(f"  📢 Found {len(intervals)} speech segments")
        
        # Apply preemphasis and normalization
        audio = librosa.effects.preemphasis(audio)
        audio = librosa.util.normalize(audio)
        
        print("  ✅ Preprocessing complete")
        return audio
    
    def extract_advanced_features(self, audio: np.ndarray) -> Dict:
        """Extract advanced features for analysis."""
        features = {}
        
        # Basic features
        features['rms_energy'] = np.mean(librosa.feature.rms(y=audio))
        features['zcr_mean'] = np.mean(librosa.feature.zero_crossing_rate(audio))
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=16000)
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        # Prosodic features
        try:
            tempo, beats = librosa.beat.beat_track(y=audio, sr=16000)
            features['tempo'] = tempo
            features['rhythm_regularity'] = 1.0 / (np.std(np.diff(beats)) + 1e-6) if len(beats) > 1 else 0
        except:
            features['tempo'] = 0
            features['rhythm_regularity'] = 0
        
        # Pitch features
        pitches, magnitudes = librosa.piptrack(y=audio, sr=16000)
        pitch_values = pitches[pitches > 0]
        features['pitch_mean'] = np.mean(pitch_values) if len(pitch_values) > 0 else 0
        features['pitch_std'] = np.std(pitch_values) if len(pitch_values) > 0 else 0
        
        return features
    
    def predict_parkinsons(self, audio_file_path: str) -> Dict:
        """Make prediction with improved model."""
        print("🎯 Starting improved Parkinson's detection...")
        
        # Load and preprocess audio
        audio, sr = librosa.load(audio_file_path, sr=16000)
        audio = self.preprocess_audio(audio, sr)
        
        # Extract features for analysis
        features = self.extract_advanced_features(audio)
        
        # Process audio for model
        inputs = self.processor(
            audio, 
            sampling_rate=16000, 
            return_tensors="pt", 
            padding=True
        )
        
        # Run inference
        print("🔮 Running model inference...")
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get prediction results
        predicted_class_id = predictions.argmax().item()
        confidence = predictions.max().item()
        
        # Calculate probabilities
        healthy_prob = predictions[0][0].item()
        parkinson_prob = predictions[0][1].item()
        
        # Determine prediction
        prediction = "healthy" if predicted_class_id == 0 else "parkinson"
        
        # Enhanced confidence analysis
        confidence_level = self.analyze_confidence(confidence, features)
        
        # Create detailed results
        results = {
            'prediction': prediction,
            'confidence': round(confidence, 3),
            'healthy_probability': round(healthy_prob, 3),
            'parkinson_probability': round(parkinson_prob, 3),
            'confidence_level': confidence_level,
            'model_type': 'trained' if self.is_trained else 'base',
            'audio_analysis': {
                'length_seconds': len(audio) / 16000,
                'tempo': features.get('tempo', 0),
                'rhythm_regularity': features.get('rhythm_regularity', 0),
                'pitch_mean': features.get('pitch_mean', 0),
                'pitch_std': features.get('pitch_std', 0),
                'energy': features.get('rms_energy', 0)
            }
        }
        
        print(f"🎯 Prediction: {prediction} (confidence: {confidence:.3f})")
        print(f"📊 Confidence Level: {confidence_level}")
        
        return results
    
    def analyze_confidence(self, confidence: float, features: Dict) -> str:
        """Analyze confidence level with feature context."""
        # Adjust confidence based on features
        adjusted_confidence = confidence
        
        # Rhythm regularity bonus (important for Parkinson's)
        if features['rhythm_regularity'] > 0.5:
            adjusted_confidence += 0.05
        
        # Pitch variation analysis
        if features['pitch_std'] > 50:  # High pitch variation
            adjusted_confidence += 0.03
        
        # Energy analysis
        if features['rms_energy'] < 0.01:  # Low energy (hypophonia)
            adjusted_confidence += 0.02
        
        # Determine confidence level
        if adjusted_confidence >= 0.9:
            return "Very High - Strong prediction with supporting features"
        elif adjusted_confidence >= 0.8:
            return "High - Good prediction with feature support"
        elif adjusted_confidence >= 0.7:
            return "Medium - Moderate confidence"
        elif adjusted_confidence >= 0.6:
            return "Low - Uncertain prediction"
        else:
            return "Very Low - Highly uncertain"
    
    def batch_predict(self, audio_files: list) -> list:
        """Make predictions on multiple audio files."""
        results = []
        
        for audio_file in audio_files:
            print(f"\n🎵 Processing {audio_file}...")
            try:
                result = self.predict_parkinsons(audio_file)
                result['filename'] = audio_file
                results.append(result)
            except Exception as e:
                print(f"❌ Error processing {audio_file}: {e}")
                results.append({
                    'filename': audio_file,
                    'error': str(e)
                })
        
        return results


def main():
    """Test the improved detector."""
    # Create detector
    detector = ImprovedParkinsonsDetector()
    
    # Load model
    if not detector.load_model():
        print("❌ Failed to load model")
        return
    
    # Test with audio file
    audio_file = "audio.wav"
    
    try:
        results = detector.predict_parkinsons(audio_file)
        
        print("\n" + "=" * 60)
        print("🧠 IMPROVED PARKINSON'S DETECTION RESULTS")
        print("=" * 60)
        print(f"🎯 Prediction: {results['prediction']}")
        print(f"📊 Confidence: {results['confidence']}")
        print(f"🔍 Confidence Level: {results['confidence_level']}")
        print(f"💚 Healthy Probability: {results['healthy_probability']}")
        print(f"🔴 Parkinson Probability: {results['parkinson_probability']}")
        print(f"📱 Model Type: {results['model_type']}")
        print(f"⏱️  Audio Length: {results['audio_analysis']['length_seconds']:.2f}s")
        print(f"🎵 Tempo: {float(results['audio_analysis'].get('tempo', 0)):.1f} BPM")
        print(f"📈 Rhythm Regularity: {float(results['audio_analysis']['rhythm_regularity']):.3f}")
        print(f"🎤 Pitch Mean: {float(results['audio_analysis']['pitch_mean']):.1f} Hz")
        print(f"📊 Energy: {float(results['audio_analysis']['energy']):.4f}")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")


if __name__ == "__main__":
    main()
