"""
Add Training Data for Parkinson's Detection

This script helps you organize and add more labeled audio files
for training the Parkinson's detection model.
"""

import os
import shutil
from typing import List, Dict
import json


class TrainingDataManager:
    """Manage training data for Parkinson's detection."""
    
    def __init__(self, data_dir: str = "training_data"):
        self.data_dir = data_dir
        self.healthy_dir = os.path.join(data_dir, "healthy")
        self.parkinson_dir = os.path.join(data_dir, "parkinson")
        
    def setup_directories(self):
        """Create training data directory structure."""
        print("📁 Setting up training data directories...")
        
        os.makedirs(self.healthy_dir, exist_ok=True)
        os.makedirs(self.parkinson_dir, exist_ok=True)
        
        print(f"✅ Created directories:")
        print(f"  💚 Healthy samples: {self.healthy_dir}")
        print(f"  🔴 Parkinson's samples: {self.parkinson_dir}")
    
    def add_audio_file(self, file_path: str, label: str, new_name: str = None):
        """Add an audio file to the training data."""
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return False
        
        # Determine destination directory
        if label.lower() in ['healthy', 'normal', 'control']:
            dest_dir = self.healthy_dir
            label_name = "healthy"
        elif label.lower() in ['parkinson', 'parkinson\'s', 'pd', 'disease']:
            dest_dir = self.parkinson_dir
            label_name = "parkinson"
        else:
            print(f"❌ Unknown label: {label}. Use 'healthy' or 'parkinson'")
            return False
        
        # Generate new filename if not provided
        if new_name is None:
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            extension = os.path.splitext(file_path)[1]
            new_name = f"{label_name}_{base_name}{extension}"
        
        # Copy file
        dest_path = os.path.join(dest_dir, new_name)
        shutil.copy2(file_path, dest_path)
        
        print(f"✅ Added {label_name} sample: {new_name}")
        return True
    
    def add_multiple_files(self, files_and_labels: List[Dict]):
        """Add multiple files with their labels."""
        print(f"📁 Adding {len(files_and_labels)} audio files...")
        
        success_count = 0
        for file_info in files_and_labels:
            file_path = file_info['file_path']
            label = file_info['label']
            new_name = file_info.get('new_name', None)
            
            if self.add_audio_file(file_path, label, new_name):
                success_count += 1
        
        print(f"✅ Successfully added {success_count}/{len(files_and_labels)} files")
        return success_count
    
    def organize_existing_files(self):
        """Organize existing audio files into training structure."""
        print("🔄 Organizing existing audio files...")
        
        # Find existing audio files
        audio_files = []
        for filename in os.listdir('.'):
            if filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg')):
                audio_files.append(filename)
        
        if not audio_files:
            print("❌ No audio files found in current directory")
            return
        
        print(f"📁 Found {len(audio_files)} audio files:")
        for i, filename in enumerate(audio_files):
            print(f"  {i+1}. {filename}")
        
        print("\n💡 To organize these files:")
        print("1. Run the interactive organizer")
        print("2. Or manually copy files to training_data/healthy/ or training_data/parkinson/")
        
        return audio_files
    
    def interactive_organizer(self):
        """Interactive organizer for audio files."""
        print("🎯 Interactive Audio File Organizer")
        print("=" * 40)
        
        # Find audio files
        audio_files = []
        for filename in os.listdir('.'):
            if filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg')):
                audio_files.append(filename)
        
        if not audio_files:
            print("❌ No audio files found in current directory")
            return
        
        print(f"📁 Found {len(audio_files)} audio files:")
        
        for i, filename in enumerate(audio_files):
            print(f"\n🎵 File {i+1}/{len(audio_files)}: {filename}")
            print("What is this audio sample?")
            print("1. Healthy/Normal speech")
            print("2. Parkinson's disease speech")
            print("3. Skip this file")
            
            while True:
                choice = input("Enter your choice (1-3): ").strip()
                
                if choice == '1':
                    self.add_audio_file(filename, 'healthy')
                    break
                elif choice == '2':
                    self.add_audio_file(filename, 'parkinson')
                    break
                elif choice == '3':
                    print("⏭️  Skipped")
                    break
                else:
                    print("❌ Invalid choice. Please enter 1, 2, or 3.")
        
        print("\n✅ File organization complete!")
    
    def create_sample_data(self):
        """Create sample training data structure."""
        print("📁 Creating sample training data structure...")
        
        # Create directories
        self.setup_directories()
        
        # Copy existing files to appropriate directories
        existing_files = {
            'healthy_1.wav': 'healthy',
            'healthy_2.wav': 'healthy',
            'audio.wav': 'parkinson'  # Assuming this is a Parkinson's sample
        }
        
        for filename, label in existing_files.items():
            if os.path.exists(filename):
                self.add_audio_file(filename, label)
            else:
                print(f"⚠️  File not found: {filename}")
        
        print("✅ Sample data structure created")
    
    def get_data_summary(self) -> Dict:
        """Get summary of training data."""
        summary = {
            'healthy_samples': 0,
            'parkinson_samples': 0,
            'total_samples': 0,
            'healthy_files': [],
            'parkinson_files': []
        }
        
        # Count healthy samples
        if os.path.exists(self.healthy_dir):
            healthy_files = [f for f in os.listdir(self.healthy_dir) 
                           if f.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg'))]
            summary['healthy_samples'] = len(healthy_files)
            summary['healthy_files'] = healthy_files
        
        # Count Parkinson's samples
        if os.path.exists(self.parkinson_dir):
            parkinson_files = [f for f in os.listdir(self.parkinson_dir) 
                             if f.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg'))]
            summary['parkinson_samples'] = len(parkinson_files)
            summary['parkinson_files'] = parkinson_files
        
        summary['total_samples'] = summary['healthy_samples'] + summary['parkinson_samples']
        
        return summary
    
    def print_data_summary(self):
        """Print training data summary."""
        summary = self.get_data_summary()
        
        print("\n📊 Training Data Summary:")
        print("=" * 30)
        print(f"💚 Healthy samples: {summary['healthy_samples']}")
        print(f"🔴 Parkinson's samples: {summary['parkinson_samples']}")
        print(f"📁 Total samples: {summary['total_samples']}")
        
        if summary['healthy_files']:
            print(f"\n💚 Healthy files:")
            for filename in summary['healthy_files']:
                print(f"  - {filename}")
        
        if summary['parkinson_files']:
            print(f"\n🔴 Parkinson's files:")
            for filename in summary['parkinson_files']:
                print(f"  - {filename}")
        
        # Recommendations
        if summary['total_samples'] < 10:
            print(f"\n💡 Recommendations:")
            print(f"  - Add more audio files for better training")
            print(f"  - Aim for at least 10-20 samples per class")
            print(f"  - Use the interactive organizer: python3 add_training_data.py --interactive")
        elif summary['healthy_samples'] == 0 or summary['parkinson_samples'] == 0:
            print(f"\n⚠️  Warning: Missing samples for one class")
            print(f"  - Need both healthy and Parkinson's samples")
        else:
            print(f"\n✅ Good data balance for training!")


def main():
    """Main function for adding training data."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Add training data for Parkinson\'s detection')
    parser.add_argument('--interactive', action='store_true', help='Run interactive organizer')
    parser.add_argument('--setup', action='store_true', help='Setup directories and organize existing files')
    parser.add_argument('--summary', action='store_true', help='Show data summary')
    
    args = parser.parse_args()
    
    # Create data manager
    manager = TrainingDataManager()
    
    if args.interactive:
        manager.interactive_organizer()
    elif args.setup:
        manager.create_sample_data()
        manager.print_data_summary()
    elif args.summary:
        manager.print_data_summary()
    else:
        # Default: setup and show summary
        manager.create_sample_data()
        manager.print_data_summary()
        
        print("\n💡 Next steps:")
        print("1. Add more audio files using: python3 add_training_data.py --interactive")
        print("2. Train the model: python3 train_parkinsons_model.py")


if __name__ == "__main__":
    main()
