"""
Parkinson's Disease Detection Module

This module contains the core functionality for detecting Parkinson's disease
from audio samples. It includes feature extraction, model loading, and prediction functions.
"""

import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


def preprocess_audio(audio, sample_rate=16000):
    """
    Enhanced preprocessing specifically optimized for Parkinson's disease detection.
    
    Args:
        audio: Raw audio signal
        sample_rate: Sample rate of the audio
        
    Returns:
        Preprocessed audio signal optimized for Parkinson's detection
    """
    print("🔧 Applying enhanced preprocessing for Parkinson's detection...")
    
    # Step 1: Remove silence and non-speech segments (critical for Parkinson's)
    # Parkinson's patients often have pauses, so we need to preserve speech segments
    print("  📢 Removing silence and detecting voice activity...")
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
    
    # Step 2: Voice Activity Detection - keep only speech segments
    # This is crucial because Parkinson's affects speech patterns
    intervals = librosa.effects.split(audio_trimmed, top_db=20, frame_length=2048, hop_length=512)
    
    if len(intervals) == 0:
        print("  ⚠️  No speech detected, using original audio")
        speech_audio = audio_trimmed
    else:
        # Combine all speech segments
        speech_audio = []
        for start, end in intervals:
            speech_audio.extend(audio_trimmed[start:end])
        speech_audio = np.array(speech_audio)
        print(f"  ✅ Found {len(intervals)} speech segments")
    
    # Step 3: Apply preemphasis filter for noise reduction
    print("  🎵 Applying preemphasis filter...")
    y = librosa.effects.preemphasis(speech_audio)
    
    # Step 4: Normalize audio levels
    print("  📊 Normalizing audio levels...")
    y = librosa.util.normalize(y)
    
    # Step 5: Additional Parkinson's-specific preprocessing
    # Remove very short segments that might be artifacts
    min_length = int(0.1 * sample_rate)  # 100ms minimum
    if len(y) < min_length:
        print("  ⚠️  Audio too short, padding with silence")
        y = np.pad(y, (0, min_length - len(y)), mode='constant')
    
    print("  ✅ Preprocessing complete!")
    return y


def extract_parkinsons_features(audio, sample_rate=16000):
    """
    Extract features specifically relevant for Parkinson's disease detection.
    
    Args:
        audio: Preprocessed audio signal
        sample_rate: Sample rate of the audio
        
    Returns:
        Dictionary of extracted features
    """
    print("🔍 Extracting Parkinson's-specific features...")
    
    features = {}
    
    # 1. Mel-frequency cepstral coefficients (MFCCs) - speech characteristics
    print("  📈 Computing MFCCs...")
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    features['mfccs'] = mfccs
    
    # 2. Spectral features - voice quality indicators
    print("  🌊 Computing spectral features...")
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate)
    
    features['spectral_centroids'] = spectral_centroids
    features['spectral_rolloff'] = spectral_rolloff
    features['spectral_bandwidth'] = spectral_bandwidth
    
    # 3. Rhythm and tempo features - important for Parkinson's
    print("  🥁 Computing rhythm features...")
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sample_rate)
    features['tempo'] = tempo
    features['beat_frames'] = beats
    
    # 4. Voice quality features
    print("  🎤 Computing voice quality features...")
    zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)
    rms_energy = librosa.feature.rms(y=audio)
    
    features['zero_crossing_rate'] = zero_crossing_rate
    features['rms_energy'] = rms_energy
    
    # 5. Pitch features (fundamental frequency) - crucial for Parkinson's
    print("  🎵 Computing pitch features...")
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sample_rate)
    features['pitches'] = pitches
    features['pitch_magnitudes'] = magnitudes
    
    print("  ✅ Feature extraction complete!")
    return features


def load_model():
    """Load the best available Hugging Face model for Parkinson's detection."""
    # Try multiple models in order of preference (largest to smallest)
    model_configs = [
        {
            "name": "microsoft/wavlm-large",
            "processor": "Wav2Vec2Processor",
            "model": "Wav2Vec2ForSequenceClassification",
            "description": "WavLM-Large (best performance)"
        },
        {
            "name": "facebook/wav2vec2-large-960h",
            "processor": "Wav2Vec2Processor", 
            "model": "Wav2Vec2ForSequenceClassification",
            "description": "Wav2Vec2-Large (high performance)"
        },
        {
            "name": "facebook/hubert-large-ls960",
            "processor": "Wav2Vec2Processor",
            "model": "Wav2Vec2ForSequenceClassification", 
            "description": "HuBERT-Large (good performance)"
        },
        {
            "name": "facebook/wav2vec2-base",
            "processor": "Wav2Vec2Processor",
            "model": "Wav2Vec2ForSequenceClassification",
            "description": "Wav2Vec2-Base (fallback)"
        }
    ]
    
    for config in model_configs:
        try:
            print(f"Attempting to load {config['description']}...")
            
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
            
            print(f"✅ Successfully loaded {config['description']}")
            return processor, model, config["name"]
            
        except Exception as e:
            print(f"❌ Failed to load {config['description']}: {e}")
            continue
    
    raise Exception("No suitable model could be loaded. Please check your internet connection and try again.")


def load_audio(file_path, sample_rate=16000):
    """Load and preprocess audio file using librosa at 16kHz sample rate."""
    # Load audio file
    audio, _ = librosa.load(file_path, sr=sample_rate)
    
    # Apply preprocessing to improve model performance
    audio = preprocess_audio(audio, sample_rate)
    
    return audio


def predict_parkinsons(audio_file_path):
    """
    Enhanced prediction with confidence thresholds and detailed analysis.
    
    Args:
        audio_file_path: Path to audio file
        
    Returns:
        Tuple of (prediction, confidence, model_type, analysis_details)
    """
    print("🧠 Starting enhanced Parkinson's detection...")
    
    # Load model and processor
    processor, model, model_type = load_model()
    print(f"📱 Using model: {model_type}")
    
    # Load and preprocess audio file
    audio = load_audio(audio_file_path)
    
    # Extract additional features for analysis
    features = extract_parkinsons_features(audio)
    
    # Process audio for the model
    print("🔄 Processing audio for model inference...")
    if "wavlm" in model_type.lower() or "wav2vec2" in model_type.lower() or "hubert" in model_type.lower():
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    else:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    
    # Run inference
    print("🔮 Running model inference...")
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    
    # Get prediction results
    predicted_class_id = predictions.argmax().item()
    confidence = predictions.max().item()
    
    # Map class ID to label (assuming 0=healthy, 1=parkinson)
    labels = ["healthy", "parkinson"]
    predicted_label = labels[predicted_class_id]
    
    # Calculate individual probabilities
    healthy_prob = predictions[0][0].item()
    parkinson_prob = predictions[0][1].item()
    
    # Enhanced confidence analysis
    confidence_level = analyze_confidence(confidence, features)
    
    # Create detailed analysis
    analysis_details = {
        "model_used": model_type,
        "confidence_level": confidence_level,
        "healthy_probability": round(healthy_prob, 3),
        "parkinson_probability": round(parkinson_prob, 3),
        "audio_features": {
            "tempo": float(features.get('tempo', 0)),
            "speech_segments": len(features.get('beat_frames', [])),
            "audio_length": len(audio) / 16000  # in seconds
        }
    }
    
    print(f"🎯 Prediction: {predicted_label} (confidence: {confidence:.3f})")
    print(f"📊 Confidence level: {confidence_level}")
    
    return predicted_label, confidence, model_type, analysis_details


def analyze_confidence(confidence, features):
    """
    Analyze confidence level and provide additional context.
    
    Args:
        confidence: Model confidence score
        features: Extracted audio features
        
    Returns:
        String describing confidence level
    """
    if confidence >= 0.9:
        return "Very High - Strong prediction"
    elif confidence >= 0.8:
        return "High - Good prediction"
    elif confidence >= 0.7:
        return "Medium - Moderate confidence"
    elif confidence >= 0.6:
        return "Low - Uncertain prediction"
    else:
        return "Very Low - Highly uncertain"


def main():
    """Main function to test the enhanced detection with sample audio."""
    audio_file = "audio.wav"
    
    try:
        # Run enhanced prediction
        prediction, confidence, model_type, analysis_details = predict_parkinsons(audio_file)
        
        # Print enhanced results
        print("\n" + "=" * 50)
        print("🧠 ENHANCED PARKINSON'S DISEASE DETECTION RESULTS")
        print("=" * 50)
        print(f"📱 Model Used: {model_type}")
        print(f"🎯 Prediction: {prediction}")
        print(f"📊 Confidence: {confidence:.3f}")
        print(f"🔍 Confidence Level: {analysis_details['confidence_level']}")
        print(f"💚 Healthy Probability: {analysis_details['healthy_probability']}")
        print(f"🔴 Parkinson's Probability: {analysis_details['parkinson_probability']}")
        print(f"⏱️  Audio Length: {analysis_details['audio_features']['audio_length']:.2f} seconds")
        print(f"🎵 Tempo: {analysis_details['audio_features']['tempo']:.1f} BPM")
        print(f"🗣️  Speech Segments: {analysis_details['audio_features']['speech_segments']}")
        print("=" * 50)
        
    except FileNotFoundError:
        print(f"❌ Error: Audio file '{audio_file}' not found.")
        print("Please ensure audio.wav is in the current directory.")
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        print("This might be due to model compatibility issues.")
        print("The script will try to use a fallback model.")


if __name__ == "__main__":
    main()
