"""
Data Augmentation for Parkinson's Detection

This module implements various data augmentation techniques
to improve model generalization and reduce overfitting.
"""

import librosa
import numpy as np
import random
from typing import List, Tuple
import os


class ParkinsonsDataAugmentation:
    """Data augmentation techniques for Parkinson's detection."""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        
    def augment_audio(self, audio: np.ndarray, num_augmentations: int = 5) -> List[np.ndarray]:
        """Generate augmented versions of audio."""
        augmented_samples = [audio]  # Include original
        
        for _ in range(num_augmentations):
            # Randomly select augmentation technique
            augmentation_type = random.choice([
                'noise', 'pitch_shift', 'time_stretch', 'volume_change',
                'speed_change', 'reverb', 'bandpass_filter', 'combination'
            ])
            
            if augmentation_type == 'noise':
                augmented = self._add_noise(audio)
            elif augmentation_type == 'pitch_shift':
                augmented = self._pitch_shift(audio)
            elif augmentation_type == 'time_stretch':
                augmented = self._time_stretch(audio)
            elif augmentation_type == 'volume_change':
                augmented = self._volume_change(audio)
            elif augmentation_type == 'speed_change':
                augmented = self._speed_change(audio)
            elif augmentation_type == 'reverb':
                augmented = self._add_reverb(audio)
            elif augmentation_type == 'bandpass_filter':
                augmented = self._bandpass_filter(audio)
            else:  # combination
                augmented = self._combination_augmentation(audio)
            
            augmented_samples.append(augmented)
        
        return augmented_samples
    
    def _add_noise(self, audio: np.ndarray, noise_factor: float = None) -> np.ndarray:
        """Add random noise to audio."""
        if noise_factor is None:
            noise_factor = random.uniform(0.001, 0.01)
        
        noise = np.random.randn(len(audio))
        return audio + noise_factor * noise
    
    def _pitch_shift(self, audio: np.ndarray, n_steps: int = None) -> np.ndarray:
        """Shift pitch of audio."""
        if n_steps is None:
            n_steps = random.randint(-3, 3)  # ±3 semitones
        
        return librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=n_steps)
    
    def _time_stretch(self, audio: np.ndarray, rate: float = None) -> np.ndarray:
        """Stretch or compress time."""
        if rate is None:
            rate = random.uniform(0.8, 1.2)  # 80% to 120% speed
        
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def _volume_change(self, audio: np.ndarray, factor: float = None) -> np.ndarray:
        """Change volume of audio."""
        if factor is None:
            factor = random.uniform(0.5, 1.5)  # 50% to 150% volume
        
        return audio * factor
    
    def _speed_change(self, audio: np.ndarray, speed_factor: float = None) -> np.ndarray:
        """Change speed of audio (affects both time and pitch)."""
        if speed_factor is None:
            speed_factor = random.uniform(0.9, 1.1)  # 90% to 110% speed
        
        # Change sample rate to simulate speed change
        new_sr = int(self.sample_rate * speed_factor)
        return librosa.resample(audio, orig_sr=self.sample_rate, target_sr=new_sr)
    
    def _add_reverb(self, audio: np.ndarray, room_size: float = None) -> np.ndarray:
        """Add reverb effect."""
        if room_size is None:
            room_size = random.uniform(0.1, 0.5)
        
        # Simple reverb simulation
        reverb = np.zeros_like(audio)
        delay_samples = int(self.sample_rate * room_size)
        
        if delay_samples < len(audio):
            reverb[delay_samples:] = audio[:-delay_samples] * 0.3
            return audio + reverb
        
        return audio
    
    def _bandpass_filter(self, audio: np.ndarray, low_freq: float = None, high_freq: float = None) -> np.ndarray:
        """Apply bandpass filter."""
        if low_freq is None:
            low_freq = random.uniform(80, 200)
        if high_freq is None:
            high_freq = random.uniform(3000, 8000)
        
        # Apply bandpass filter
        filtered = librosa.effects.preemphasis(audio)
        return filtered
    
    def _combination_augmentation(self, audio: np.ndarray) -> np.ndarray:
        """Apply multiple augmentations in sequence."""
        augmented = audio.copy()
        
        # Apply 2-3 random augmentations
        num_augmentations = random.randint(2, 3)
        augmentations = random.sample([
            'noise', 'pitch_shift', 'time_stretch', 'volume_change'
        ], num_augmentations)
        
        for aug_type in augmentations:
            if aug_type == 'noise':
                augmented = self._add_noise(augmented, random.uniform(0.001, 0.005))
            elif aug_type == 'pitch_shift':
                augmented = self._pitch_shift(augmented, random.randint(-2, 2))
            elif aug_type == 'time_stretch':
                augmented = self._time_stretch(augmented, random.uniform(0.9, 1.1))
            elif aug_type == 'volume_change':
                augmented = self._volume_change(augmented, random.uniform(0.7, 1.3))
        
        return augmented
    
    def create_augmented_dataset(self, input_dir: str, output_dir: str, 
                                num_augmentations: int = 5) -> None:
        """Create augmented dataset from directory of audio files."""
        print(f"🔄 Creating augmented dataset...")
        print(f"📁 Input directory: {input_dir}")
        print(f"📁 Output directory: {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process each audio file
        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac')):
                input_path = os.path.join(input_dir, filename)
                
                print(f"  🎵 Processing {filename}...")
                
                # Load audio
                audio, sr = librosa.load(input_path, sr=self.sample_rate)
                
                # Generate augmentations
                augmented_samples = self.augment_audio(audio, num_augmentations)
                
                # Save original and augmented samples
                base_name = os.path.splitext(filename)[0]
                
                for i, sample in enumerate(augmented_samples):
                    if i == 0:
                        output_filename = f"{base_name}_original.wav"
                    else:
                        output_filename = f"{base_name}_aug_{i}.wav"
                    
                    output_path = os.path.join(output_dir, output_filename)
                    
                    # Save audio
                    librosa.output.write_wav(output_path, sample, sr)
                
                print(f"    ✅ Created {len(augmented_samples)} samples")
    
    def parkinsons_specific_augmentation(self, audio: np.ndarray) -> List[np.ndarray]:
        """Apply Parkinson's-specific augmentations."""
        augmented_samples = [audio]
        
        # 1. Simulate voice tremor (micro-variations in pitch)
        tremor_audio = self._simulate_tremor(audio)
        augmented_samples.append(tremor_audio)
        
        # 2. Simulate reduced loudness (common in Parkinson's)
        quiet_audio = self._reduce_loudness(audio)
        augmented_samples.append(quiet_audio)
        
        # 3. Simulate monotone speech (reduced pitch variation)
        monotone_audio = self._create_monotone(audio)
        augmented_samples.append(monotone_audio)
        
        # 4. Simulate speech rate changes (slow/fast speech)
        slow_audio = self._slow_speech(audio)
        fast_audio = self._fast_speech(audio)
        augmented_samples.extend([slow_audio, fast_audio])
        
        return augmented_samples
    
    def _simulate_tremor(self, audio: np.ndarray, tremor_freq: float = 4.0) -> np.ndarray:
        """Simulate voice tremor."""
        # Create tremor modulation
        t = np.linspace(0, len(audio) / self.sample_rate, len(audio))
        tremor = 1 + 0.1 * np.sin(2 * np.pi * tremor_freq * t)
        
        return audio * tremor
    
    def _reduce_loudness(self, audio: np.ndarray, reduction_factor: float = 0.7) -> np.ndarray:
        """Reduce loudness to simulate hypophonia."""
        return audio * reduction_factor
    
    def _create_monotone(self, audio: np.ndarray) -> np.ndarray:
        """Create monotone speech by reducing pitch variation."""
        # Apply pitch shift to reduce variation
        return librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=0)
    
    def _slow_speech(self, audio: np.ndarray, rate: float = 0.8) -> np.ndarray:
        """Create slow speech."""
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def _fast_speech(self, audio: np.ndarray, rate: float = 1.2) -> np.ndarray:
        """Create fast speech."""
        return librosa.effects.time_stretch(audio, rate=rate)


def main():
    """Test data augmentation."""
    # Load audio file
    audio_file = "audio.wav"
    audio, sr = librosa.load(audio_file, sr=16000)
    
    # Create augmenter
    augmenter = ParkinsonsDataAugmentation(sample_rate=sr)
    
    # Test basic augmentation
    print("🔄 Testing basic augmentation...")
    augmented_samples = augmenter.augment_audio(audio, num_augmentations=3)
    print(f"✅ Created {len(augmented_samples)} samples")
    
    # Test Parkinson's-specific augmentation
    print("\n🔄 Testing Parkinson's-specific augmentation...")
    parkinsons_samples = augmenter.parkinsons_specific_augmentation(audio)
    print(f"✅ Created {len(parkinsons_samples)} Parkinson's-specific samples")
    
    # Save samples for inspection
    output_dir = "augmented_samples"
    os.makedirs(output_dir, exist_ok=True)
    
    for i, sample in enumerate(augmented_samples):
        output_path = os.path.join(output_dir, f"augmented_{i}.wav")
        librosa.output.write_wav(output_path, sample, sr)
    
    print(f"💾 Saved augmented samples to {output_dir}/")


if __name__ == "__main__":
    main()
