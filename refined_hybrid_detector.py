#!/usr/bin/env python3
"""
Refined Hybrid Parkinson's Disease Detector
===========================================

A refined hybrid approach that better balances healthy and Parkinson's detection:
- Smart adaptive thresholds based on initial prediction
- Refined confidence boosting with better thresholds
- Optimized ensemble weights for different scenarios
- Better balance between sensitivity and specificity
"""

import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
import librosa
import soundfile as sf
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings("ignore")

class RefinedHybridDetector:
    """
    Refined Hybrid Parkinson's Disease Detector
    
    Features:
    - Smart adaptive ensemble weights
    - Refined dynamic Parkinson's threshold (50-75%)
    - Balanced confidence boosting
    - Optimized for both healthy and Parkinson's detection
    """
    
    def __init__(self):
        """Initialize the refined hybrid detector."""
        print("🔄 Loading refined hybrid Parkinson's detection ensemble...")
        
        # Load models
        self.large_model = Wav2Vec2ForSequenceClassification.from_pretrained(
            "facebook/wav2vec2-large-960h",
            num_labels=2,
            problem_type="single_label_classification"
        )
        self.large_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h")
        
        self.base_model = Wav2Vec2ForSequenceClassification.from_pretrained(
            "facebook/wav2vec2-base",
            num_labels=2,
            problem_type="single_label_classification"
        )
        self.base_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        
        # Base ensemble weights
        self.base_weights = {
            'wav2vec2_large': 0.5,
            'wav2vec2_base': 0.5
        }
        
        # Refined confidence boosting thresholds
        # For healthy detection (conservative)
        self.healthy_shimmer_threshold = 0.6
        self.healthy_jitter_threshold = 0.03
        self.healthy_rhythm_threshold = 0.3
        self.healthy_tempo_threshold = 80
        self.healthy_pitch_threshold = 0.06
        
        # For Parkinson's detection (moderate)
        self.parkinson_shimmer_threshold = 0.2
        self.parkinson_jitter_threshold = 0.015
        self.parkinson_rhythm_threshold = 0.25
        self.parkinson_tempo_threshold = 100
        self.parkinson_pitch_threshold = 0.08
        
        print("✅ Loaded Wav2Vec2-Large (Refined Hybrid Weight: Dynamic)")
        print("✅ Loaded Wav2Vec2-Base (Refined Hybrid Weight: Dynamic)")
        print("📊 Refined hybrid ensemble weights for optimal performance")
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """Apply refined preprocessing to audio."""
        print("🔧 Applying refined preprocessing...")
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Remove silence (refined approach)
        intervals = librosa.effects.split(audio, top_db=23)  # Balanced silence removal
        if len(intervals) > 0:
            audio = np.concatenate([audio[start:end] for start, end in intervals])
        
        # Ensure minimum length
        min_length = 1.3  # 1.3 second minimum
        if len(audio) < sr * min_length:
            # Pad if too short
            audio = np.pad(audio, (0, int(sr * min_length) - len(audio)), mode='constant')
        else:
            # Trim to reasonable length (max 8.5 seconds)
            max_length = 8.5
            if len(audio) > sr * max_length:
                audio = audio[:int(sr * max_length)]
        
        print(f"  ✅ Refined audio: {len(audio)/sr:.2f}s")
        return audio
    
    def extract_voice_features(self, audio_path: str) -> Dict[str, float]:
        """Extract voice features for confidence boosting."""
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # Preprocess audio
            intervals = librosa.effects.split(audio, top_db=23)
            if len(intervals) > 0:
                audio = np.concatenate([audio[start:end] for start, end in intervals])
            
            # Extract features
            features = {}
            
            # Pitch features
            pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, threshold=0.1)
            pitch_values = pitches[pitches > 0]
            if len(pitch_values) > 0:
                features['pitch_mean'] = np.mean(pitch_values)
                features['pitch_std'] = np.std(pitch_values)
                features['pitch_variation'] = features['pitch_std'] / features['pitch_mean'] if features['pitch_mean'] > 0 else 0
            else:
                features['pitch_mean'] = 0
                features['pitch_std'] = 0
                features['pitch_variation'] = 0
            
            # Jitter (pitch period variation)
            if len(pitch_values) > 1:
                jitter = np.std(np.diff(pitch_values)) / np.mean(pitch_values) if np.mean(pitch_values) > 0 else 0
                features['jitter'] = jitter
            else:
                features['jitter'] = 0
            
            # Shimmer (amplitude variation)
            frame_length = 2048
            hop_length = 512
            stft = librosa.stft(audio, n_fft=frame_length, hop_length=hop_length)
            magnitude = np.abs(stft)
            if magnitude.size > 0:
                shimmer = np.std(magnitude) / np.mean(magnitude) if np.mean(magnitude) > 0 else 0
                features['shimmer'] = shimmer
            else:
                features['shimmer'] = 0
            
            # Spectral features
            features['spectral_centroid'] = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
            features['zero_crossing_rate'] = np.mean(librosa.feature.zero_crossing_rate(audio))
            
            # Tempo
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
            features['tempo'] = tempo
            
            # Rhythm regularity
            onset_frames = librosa.onset.onset_detect(y=audio, sr=sr)
            if len(onset_frames) > 1:
                intervals = np.diff(onset_frames)
                rhythm_regularity = 1.0 - (np.std(intervals) / np.mean(intervals)) if np.mean(intervals) > 0 else 0
                features['rhythm_regularity'] = max(0, rhythm_regularity)
            else:
                features['rhythm_regularity'] = 1.0
            
            return features
            
        except Exception as e:
            print(f"⚠️  Error extracting features: {e}")
            return {
                'pitch_mean': 0, 'pitch_std': 0, 'pitch_variation': 0,
                'jitter': 0, 'shimmer': 0, 'spectral_centroid': 0,
                'zero_crossing_rate': 0, 'tempo': 0, 'rhythm_regularity': 1.0
            }
    
    def predict_parkinsons(self, audio_file_path: str) -> Dict:
        """
        Predict Parkinson's disease from audio file using refined hybrid approach.
        
        Returns:
            Dictionary with prediction results
        """
        print("🧠 Starting Refined Hybrid Parkinson's Detection...")
        
        try:
            # Preprocess audio
            audio = self.preprocess_audio(audio_file_path)
            
            # Extract voice features
            print("🔍 Extracting refined features...")
            voice_features = self.extract_voice_features(audio_file_path)
            
            # Get initial predictions from both models
            print("🔮 Running refined ensemble prediction...")
            
            # Large model prediction
            large_inputs = self.large_processor(audio, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                large_outputs = self.large_model(**large_inputs)
                large_probs = torch.softmax(large_outputs.logits, dim=-1)
                large_parkinson_prob = large_probs[0][1].item()
                large_healthy_prob = large_probs[0][0].item()
            
            # Base model prediction
            base_inputs = self.base_processor(audio, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                base_outputs = self.base_model(**base_inputs)
                base_probs = torch.softmax(base_outputs.logits, dim=-1)
                base_parkinson_prob = base_probs[0][1].item()
                base_healthy_prob = base_probs[0][0].item()
            
            # Initial ensemble prediction
            initial_parkinson_prob = (
                large_parkinson_prob * self.base_weights['wav2vec2_large'] +
                base_parkinson_prob * self.base_weights['wav2vec2_base']
            )
            
            print(f"  📊 wav2vec2_large: {'parkinson' if large_parkinson_prob > 0.5 else 'healthy'} ({large_parkinson_prob:.3f})")
            print(f"  📊 wav2vec2_base: {'parkinson' if base_parkinson_prob > 0.5 else 'healthy'} ({base_parkinson_prob:.3f})")
            print(f"  📊 Initial ensemble: {initial_parkinson_prob:.3f}")
            
            # Smart adaptive strategy
            if initial_parkinson_prob > 0.65:
                # Likely Parkinson's - use Parkinson's-optimized approach
                print("🎯 Using PARKINSON-OPTIMIZED approach")
                ensemble_weights = {
                    'wav2vec2_large': 0.6,  # Slightly favor Large model
                    'wav2vec2_base': 0.4    # Slightly reduce Base model
                }
                parkinsons_threshold = 0.50  # Lower threshold for sensitivity
                use_parkinson_boost = True
            elif initial_parkinson_prob < 0.35:
                # Likely healthy - use healthy-optimized approach
                print("🎯 Using HEALTHY-OPTIMIZED approach")
                ensemble_weights = {
                    'wav2vec2_large': 0.4,  # Slightly reduce Large model
                    'wav2vec2_base': 0.6    # Slightly favor Base model
                }
                parkinsons_threshold = 0.75  # Higher threshold for specificity
                use_parkinson_boost = False
            else:
                # Uncertain - use balanced approach
                print("🎯 Using BALANCED approach")
                ensemble_weights = {
                    'wav2vec2_large': 0.5,
                    'wav2vec2_base': 0.5
                }
                parkinsons_threshold = 0.60  # Moderate threshold
                use_parkinson_boost = initial_parkinson_prob > 0.5
            
            # Recalculate ensemble with adaptive weights
            ensemble_parkinson_prob = (
                large_parkinson_prob * ensemble_weights['wav2vec2_large'] +
                base_parkinson_prob * ensemble_weights['wav2vec2_base']
            )
            ensemble_healthy_prob = 1.0 - ensemble_parkinson_prob
            
            print(f"  📊 Adaptive weights: Large={ensemble_weights['wav2vec2_large']:.1f}, Base={ensemble_weights['wav2vec2_base']:.1f}")
            print(f"  📊 Adaptive threshold: {parkinsons_threshold:.1%}")
            
            # Apply refined confidence boosting
            print("📈 Applying refined confidence boost...")
            boosted_prob = ensemble_parkinson_prob
            boost_factors = []
            boost_amount = 0.0
            
            if use_parkinson_boost:
                # Use Parkinson's-optimized thresholds
                if voice_features.get('shimmer', 0) > self.parkinson_shimmer_threshold:
                    boost_amount += 0.08
                    boost_factors.append(f"Parkinson shimmer (+0.08)")
                
                if voice_features.get('jitter', 0) > self.parkinson_jitter_threshold:
                    boost_amount += 0.06
                    boost_factors.append(f"Parkinson jitter (+0.06)")
                
                if voice_features.get('rhythm_regularity', 1.0) < (1.0 - self.parkinson_rhythm_threshold):
                    boost_amount += 0.05
                    boost_factors.append(f"Parkinson irregularity (+0.05)")
                
                if voice_features.get('tempo', 0) < self.parkinson_tempo_threshold:
                    boost_amount += 0.04
                    boost_factors.append(f"Parkinson tempo (+0.04)")
                
                if voice_features.get('pitch_variation', 0) < self.parkinson_pitch_threshold:
                    boost_amount += 0.03
                    boost_factors.append(f"Parkinson pitch variation (+0.03)")
            else:
                # Use healthy-optimized thresholds
                if voice_features.get('shimmer', 0) > self.healthy_shimmer_threshold:
                    boost_amount += 0.06
                    boost_factors.append(f"Healthy shimmer (+0.06)")
                
                if voice_features.get('jitter', 0) > self.healthy_jitter_threshold:
                    boost_amount += 0.04
                    boost_factors.append(f"Healthy jitter (+0.04)")
                
                if voice_features.get('rhythm_regularity', 1.0) < (1.0 - self.healthy_rhythm_threshold):
                    boost_amount += 0.03
                    boost_factors.append(f"Healthy irregularity (+0.03)")
                
                if voice_features.get('tempo', 0) < self.healthy_tempo_threshold:
                    boost_amount += 0.02
                    boost_factors.append(f"Healthy tempo (+0.02)")
                
                if voice_features.get('pitch_variation', 0) < self.healthy_pitch_threshold:
                    boost_amount += 0.02
                    boost_factors.append(f"Healthy pitch variation (+0.02)")
            
            # Apply boost
            if boost_amount > 0:
                boosted_prob = min(0.95, ensemble_parkinson_prob + boost_amount)
                print(f"  ✅ Confidence boosted: {ensemble_parkinson_prob:.3f} → {boosted_prob:.3f}")
                for factor in boost_factors:
                    print(f"    {factor}")
            else:
                print("  ⚠️  No confidence boosters applied (refined thresholds)")
            
            # Make final prediction
            if boosted_prob >= parkinsons_threshold:
                prediction = "parkinson"
                confidence = boosted_prob
            else:
                prediction = "healthy"
                confidence = 1.0 - boosted_prob
            
            # Determine confidence level
            if confidence >= 0.8:
                confidence_level = "High - Very confident"
            elif confidence >= 0.7:
                confidence_level = "Medium - Moderate confidence"
            elif confidence >= 0.6:
                confidence_level = "Low - Some uncertainty"
            else:
                confidence_level = "Very Low - Highly uncertain"
            
            print(f"🎯 Final Prediction: {prediction} ({confidence:.1%})")
            print(f"📊 Confidence Level: {confidence_level}")
            
            # Prepare analysis details
            analysis_details = {
                'prediction': prediction,
                'confidence': confidence,
                'confidence_level': confidence_level,
                'parkinson_probability': boosted_prob,
                'healthy_probability': 1.0 - boosted_prob,
                'confidence_boost': boost_amount,
                'boost_factors': boost_factors,
                'model_type': 'Refined Hybrid Detector',
                'parkinson_threshold': parkinsons_threshold,
                'ensemble_weights': ensemble_weights,
                'initial_prediction': initial_parkinson_prob,
                'adaptive_strategy': 'parkinson-optimized' if use_parkinson_boost else 'healthy-optimized',
                'voice_features': voice_features,
                'audio_analysis': {
                    'length_seconds': len(audio) / 16000,
                    'tempo': voice_features.get('tempo', 0),
                    'energy': np.mean(audio**2),
                    'pitch_mean': voice_features.get('pitch_mean', 0),
                    'rhythm_regularity': voice_features.get('rhythm_regularity', 1.0)
                }
            }
            
            return analysis_details
            
        except Exception as e:
            print(f"❌ Error in prediction: {e}")
            return {"error": str(e), "prediction": "error", "confidence": 0.0, "confidence_level": "Error"}

if __name__ == "__main__":
    # Test the refined hybrid detector
    detector = RefinedHybridDetector()
    
    # Test on a sample file
    test_file = "HC_AH/AH_904H_85B22FC1-BA09-4A17-A374-B00B2445CD27.wav"
    print(f"\n🧪 Testing refined hybrid detector on: {test_file}")
    
    result = detector.predict_parkinsons(test_file)
    print(f"\n📊 Result: {result['prediction']} ({result['confidence']:.1%}) - {result['confidence_level']}")
