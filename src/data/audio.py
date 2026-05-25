"""Audio feature extraction and preprocessing."""

import numpy as np
import librosa
from pathlib import Path
from typing import Tuple, Optional


class AudioPreprocessor:
    """Extract MFCC and other audio features from WAV files."""
    
    def __init__(
        self,
        sr: int = 22050,
        n_mfcc: int = 40,
        n_fft: int = 2048,
        hop_length: int = 512,
    ):
        """
        Initialize audio preprocessor.
        
        Args:
            sr: Sampling rate
            n_mfcc: Number of MFCC coefficients
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
        """
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract_mfcc(self, audio_path: str) -> np.ndarray:
        """
        Extract MFCC features from WAV file.
        
        Args:
            audio_path: Path to WAV file
        
        Returns:
            MFCC features of shape [n_mfcc, time_steps]
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr)
            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
            return mfcc
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return np.zeros((self.n_mfcc, 32), dtype=np.float32)
    
    def extract_features(self, audio_path: str) -> Tuple[np.ndarray, float]:
        """
        Extract multiple features from audio.
        
        Args:
            audio_path: Path to WAV file
        
        Returns:
            Tuple of (features, energy)
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # MFCC
            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
            
            # Spectral features
            energy = np.sqrt(np.mean(y ** 2))
            
            # Delta MFCC (velocity)
            delta_mfcc = librosa.feature.delta(mfcc)
            
            # Combine features: [mfcc + delta_mfcc]
            # Use mean pooling over time to get fixed size
            features = np.vstack([mfcc, delta_mfcc])  # [80, time_steps]
            features_mean = np.mean(features, axis=1)  # [80]
            
            return features_mean.astype(np.float32), float(energy)
        except Exception as e:
            print(f"Error extracting features from {audio_path}: {e}")
            return np.zeros(80, dtype=np.float32), 0.0
    
    def extract_and_pad(
        self,
        audio_path: str,
        time_steps: int = 32,
    ) -> np.ndarray:
        """
        Extract MFCC and pad/truncate to fixed time steps.
        
        Args:
            audio_path: Path to WAV file
            time_steps: Target time steps
        
        Returns:
            MFCC of shape [time_steps, n_mfcc]
        """
        try:
            mfcc = self.extract_mfcc(audio_path)
            
            # Transpose to [time_steps, n_mfcc]
            mfcc = mfcc.T
            
            # Pad or truncate to target length
            if mfcc.shape[0] < time_steps:
                pad_width = ((0, time_steps - mfcc.shape[0]), (0, 0))
                mfcc = np.pad(mfcc, pad_width, mode='constant', constant_values=0)
            else:
                mfcc = mfcc[:time_steps]
            
            return mfcc.astype(np.float32)
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return np.zeros((time_steps, self.n_mfcc), dtype=np.float32)
    
    def normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features to zero mean and unit variance."""
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True) + 1e-8
        return (features - mean) / std
