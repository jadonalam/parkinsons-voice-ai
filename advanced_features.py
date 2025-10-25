"""
Advanced Feature Engineering for Parkinson's Detection

This module implements sophisticated feature extraction specifically
designed for Parkinson's disease detection from speech.
"""

import librosa
import numpy as np
import scipy.stats as stats
from scipy.signal import find_peaks
import pandas as pd
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class AdvancedParkinsonsFeatures:
    """Advanced feature extraction for Parkinson's detection."""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        
    def extract_comprehensive_features(self, audio: np.ndarray) -> Dict:
        """Extract comprehensive features for Parkinson's detection."""
        print("🔍 Extracting advanced Parkinson's features...")
        
        features = {}
        
        # 1. Basic audio features
        features.update(self._extract_basic_features(audio))
        
        # 2. Spectral features
        features.update(self._extract_spectral_features(audio))
        
        # 3. Prosodic features (rhythm, stress, intonation)
        features.update(self._extract_prosodic_features(audio))
        
        # 4. Voice quality features
        features.update(self._extract_voice_quality_features(audio))
        
        # 5. Jitter and shimmer (voice instability)
        features.update(self._extract_instability_features(audio))
        
        # 6. Formant features
        features.update(self._extract_formant_features(audio))
        
        # 7. Temporal features
        features.update(self._extract_temporal_features(audio))
        
        # 8. Statistical features
        features.update(self._extract_statistical_features(audio))
        
        print(f"✅ Extracted {len(features)} advanced features")
        return features
    
    def _extract_basic_features(self, audio: np.ndarray) -> Dict:
        """Extract basic audio features."""
        features = {}
        
        # Energy features
        features['rms_energy'] = np.mean(librosa.feature.rms(y=audio))
        features['energy_std'] = np.std(librosa.feature.rms(y=audio))
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        return features
    
    def _extract_spectral_features(self, audio: np.ndarray) -> Dict:
        """Extract spectral features."""
        features = {}
        
        # MFCCs with more coefficients
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=20)
        for i in range(mfccs.shape[0]):
            features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
        
        # Spectral contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=self.sample_rate)
        features['spectral_contrast_mean'] = np.mean(spectral_contrast)
        features['spectral_contrast_std'] = np.std(spectral_contrast)
        
        return features
    
    def _extract_prosodic_features(self, audio: np.ndarray) -> Dict:
        """Extract prosodic features (rhythm, stress, intonation)."""
        features = {}
        
        # Tempo and rhythm
        tempo, beats = librosa.beat.beat_track(y=audio, sr=self.sample_rate)
        features['tempo'] = tempo
        features['beat_count'] = len(beats)
        
        # Rhythm regularity (important for Parkinson's)
        if len(beats) > 1:
            beat_intervals = np.diff(beats)
            features['rhythm_regularity'] = 1.0 / (np.std(beat_intervals) + 1e-6)
            features['rhythm_mean_interval'] = np.mean(beat_intervals)
        else:
            features['rhythm_regularity'] = 0
            features['rhythm_mean_interval'] = 0
        
        # Pitch features
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
        pitch_values = pitches[pitches > 0]
        
        if len(pitch_values) > 0:
            features['pitch_mean'] = np.mean(pitch_values)
            features['pitch_std'] = np.std(pitch_values)
            features['pitch_range'] = np.max(pitch_values) - np.min(pitch_values)
            features['pitch_median'] = np.median(pitch_values)
        else:
            features['pitch_mean'] = 0
            features['pitch_std'] = 0
            features['pitch_range'] = 0
            features['pitch_median'] = 0
        
        return features
    
    def _extract_voice_quality_features(self, audio: np.ndarray) -> Dict:
        """Extract voice quality features."""
        features = {}
        
        # Harmonic-to-noise ratio (HNR)
        try:
            hnr = self._calculate_hnr(audio)
            features['hnr_mean'] = np.mean(hnr)
            features['hnr_std'] = np.std(hnr)
        except:
            features['hnr_mean'] = 0
            features['hnr_std'] = 0
        
        # Spectral flatness
        spectral_flatness = librosa.feature.spectral_flatness(y=audio)
        features['spectral_flatness_mean'] = np.mean(spectral_flatness)
        features['spectral_flatness_std'] = np.std(spectral_flatness)
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        
        return features
    
    def _extract_instability_features(self, audio: np.ndarray) -> Dict:
        """Extract jitter and shimmer (voice instability)."""
        features = {}
        
        # Jitter (pitch period variation)
        try:
            jitter = self._calculate_jitter(audio)
            features['jitter_mean'] = np.mean(jitter) if len(jitter) > 0 else 0
            features['jitter_std'] = np.std(jitter) if len(jitter) > 0 else 0
        except:
            features['jitter_mean'] = 0
            features['jitter_std'] = 0
        
        # Shimmer (amplitude variation)
        try:
            shimmer = self._calculate_shimmer(audio)
            features['shimmer_mean'] = np.mean(shimmer) if len(shimmer) > 0 else 0
            features['shimmer_std'] = np.std(shimmer) if len(shimmer) > 0 else 0
        except:
            features['shimmer_mean'] = 0
            features['shimmer_std'] = 0
        
        return features
    
    def _extract_formant_features(self, audio: np.ndarray) -> Dict:
        """Extract formant features."""
        features = {}
        
        # Formant frequencies (F1, F2, F3)
        try:
            formants = self._extract_formants(audio)
            for i, formant in enumerate(formants[:3]):  # First 3 formants
                features[f'formant_{i+1}_mean'] = np.mean(formant) if len(formant) > 0 else 0
                features[f'formant_{i+1}_std'] = np.std(formant) if len(formant) > 0 else 0
        except:
            for i in range(3):
                features[f'formant_{i+1}_mean'] = 0
                features[f'formant_{i+1}_std'] = 0
        
        return features
    
    def _extract_temporal_features(self, audio: np.ndarray) -> Dict:
        """Extract temporal features."""
        features = {}
        
        # Speech rate (syllables per second)
        try:
            speech_rate = self._calculate_speech_rate(audio)
            features['speech_rate'] = speech_rate
        except:
            features['speech_rate'] = 0
        
        # Pause features
        try:
            pause_features = self._extract_pause_features(audio)
            features.update(pause_features)
        except:
            features['pause_count'] = 0
            features['pause_duration_mean'] = 0
        
        return features
    
    def _extract_statistical_features(self, audio: np.ndarray) -> Dict:
        """Extract statistical features."""
        features = {}
        
        # Statistical moments
        features['skewness'] = stats.skew(audio)
        features['kurtosis'] = stats.kurtosis(audio)
        
        # Percentiles
        features['percentile_25'] = np.percentile(audio, 25)
        features['percentile_75'] = np.percentile(audio, 75)
        features['percentile_90'] = np.percentile(audio, 90)
        
        # Range and variance
        features['range'] = np.max(audio) - np.min(audio)
        features['variance'] = np.var(audio)
        
        return features
    
    def _calculate_hnr(self, audio: np.ndarray) -> np.ndarray:
        """Calculate harmonic-to-noise ratio."""
        # Simplified HNR calculation
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        
        # Find peaks (harmonics)
        peaks, _ = find_peaks(magnitude.mean(axis=1))
        
        if len(peaks) > 0:
            harmonic_energy = np.sum(magnitude[peaks])
            total_energy = np.sum(magnitude)
            noise_energy = total_energy - harmonic_energy
            
            if noise_energy > 0:
                hnr = 10 * np.log10(harmonic_energy / noise_energy)
                return np.array([hnr])
        
        return np.array([0])
    
    def _calculate_jitter(self, audio: np.ndarray) -> np.ndarray:
        """Calculate jitter (pitch period variation)."""
        # Simplified jitter calculation
        pitches, _ = librosa.piptrack(y=audio, sr=self.sample_rate)
        pitch_values = pitches[pitches > 0]
        
        if len(pitch_values) < 2:
            return np.array([0])
        
        # Calculate period variations
        periods = 1.0 / pitch_values
        jitter_values = np.abs(np.diff(periods)) / np.mean(periods)
        
        return jitter_values
    
    def _calculate_shimmer(self, audio: np.ndarray) -> np.ndarray:
        """Calculate shimmer (amplitude variation)."""
        # Simplified shimmer calculation
        frame_length = 1024
        hop_length = 512
        
        # Calculate frame energies
        energies = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i + frame_length]
            energy = np.sum(frame ** 2)
            energies.append(energy)
        
        if len(energies) < 2:
            return np.array([0])
        
        # Calculate amplitude variations
        shimmer_values = np.abs(np.diff(energies)) / np.mean(energies)
        
        return shimmer_values
    
    def _extract_formants(self, audio: np.ndarray) -> List[np.ndarray]:
        """Extract formant frequencies."""
        # Simplified formant extraction
        formants = []
        
        # Use LPC to estimate formants
        try:
            # This is a simplified approach - in practice, you'd use more sophisticated methods
            stft = librosa.stft(audio)
            magnitude = np.abs(stft)
            
            # Find spectral peaks as formant candidates
            for frame in magnitude.T:
                peaks, _ = find_peaks(frame, height=np.max(frame) * 0.1)
                if len(peaks) >= 3:
                    formant_freqs = librosa.fft_frequencies(sr=self.sample_rate)[peaks[:3]]
                    formants.append(formant_freqs)
                else:
                    formants.append(np.array([0, 0, 0]))
        except:
            formants = [np.array([0, 0, 0])]
        
        return formants
    
    def _calculate_speech_rate(self, audio: np.ndarray) -> float:
        """Calculate speech rate (syllables per second)."""
        # Simplified speech rate calculation
        # In practice, you'd use more sophisticated syllable detection
        
        # Use onset detection as a proxy for syllables
        onsets = librosa.onset.onset_detect(y=audio, sr=self.sample_rate)
        
        if len(onsets) > 0:
            duration = len(audio) / self.sample_rate
            speech_rate = len(onsets) / duration
            return speech_rate
        
        return 0.0
    
    def _extract_pause_features(self, audio: np.ndarray) -> Dict:
        """Extract pause-related features."""
        features = {}
        
        # Detect pauses using energy threshold
        frame_length = 1024
        hop_length = 512
        energy_threshold = 0.01
        
        energies = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i + frame_length]
            energy = np.sum(frame ** 2)
            energies.append(energy)
        
        # Find pauses (low energy regions)
        pause_frames = [i for i, energy in enumerate(energies) if energy < energy_threshold]
        
        if len(pause_frames) > 0:
            features['pause_count'] = len(pause_frames)
            features['pause_duration_mean'] = np.mean(pause_frames) * hop_length / self.sample_rate
        else:
            features['pause_count'] = 0
            features['pause_duration_mean'] = 0
        
        return features


def main():
    """Test the advanced feature extraction."""
    # Load audio file
    audio_file = "audio.wav"
    audio, sr = librosa.load(audio_file, sr=16000)
    
    # Create feature extractor
    extractor = AdvancedParkinsonsFeatures(sample_rate=sr)
    
    # Extract features
    features = extractor.extract_comprehensive_features(audio)
    
    # Display results
    print(f"\n📊 Extracted {len(features)} advanced features:")
    print("=" * 50)
    
    # Group features by category
    categories = {
        'Basic': [k for k in features.keys() if any(x in k for x in ['rms', 'zcr', 'spectral_centroid'])],
        'MFCC': [k for k in features.keys() if 'mfcc' in k],
        'Prosodic': [k for k in features.keys() if any(x in k for x in ['tempo', 'pitch', 'rhythm'])],
        'Voice Quality': [k for k in features.keys() if any(x in k for x in ['hnr', 'spectral_flatness'])],
        'Instability': [k for k in features.keys() if any(x in k for x in ['jitter', 'shimmer'])],
        'Formant': [k for k in features.keys() if 'formant' in k],
        'Temporal': [k for k in features.keys() if any(x in k for x in ['speech_rate', 'pause'])],
        'Statistical': [k for k in features.keys() if any(x in k for x in ['skewness', 'kurtosis', 'percentile'])]
    }
    
    for category, feature_list in categories.items():
        if feature_list:
            print(f"\n{category} Features ({len(feature_list)}):")
            for feature in feature_list[:5]:  # Show first 5 features
                value = features[feature]
                if isinstance(value, np.ndarray):
                    print(f"  {feature}: {np.mean(value):.4f} (mean)")
                else:
                    print(f"  {feature}: {value:.4f}")
            if len(feature_list) > 5:
                print(f"  ... and {len(feature_list) - 5} more")


if __name__ == "__main__":
    main()
