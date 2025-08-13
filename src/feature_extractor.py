"""
Gait Feature Extractor
This module extracts unique features from walking sensor data
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt

class GaitFeatureExtractor:
    def __init__(self, window_size=2.0, overlap=0.5, sampling_rate=100):
        """
        Initialize the feature extractor
        
        Args:
            window_size (float): Size of analysis window in seconds
            overlap (float): Overlap between windows (0.0 to 1.0)
            sampling_rate (int): Sampling rate of the sensor data (Hz)
        """
        self.window_size = window_size
        self.overlap = overlap
        self.sampling_rate = sampling_rate
        self.window_samples = int(window_size * sampling_rate)
        self.step_size = int(self.window_samples * (1 - overlap))
        
    def extract_features_from_data(self, data):
        """
        Extract features from a complete dataset
        
        Args:
            data (pandas.DataFrame): Sensor data with columns: timestamp, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, person_id
            
        Returns:
            pandas.DataFrame: Feature matrix with one row per window
        """
        
        features_list = []
        
        # Group by person to process each person's data separately
        for person_id in data['person_id'].unique():
            person_data = data[data['person_id'] == person_id].copy()
            person_features = self._extract_features_from_person(person_data)
            features_list.extend(person_features)
            
        # Convert to DataFrame
        features_df = pd.DataFrame(features_list)
        
        print(f"✅ Extracted {len(features_df)} feature windows from {len(data['person_id'].unique())} people")
        print(f"📊 Feature dimensions: {features_df.shape}")
        
        return features_df
    
    def _extract_features_from_person(self, person_data):
        """Extract features from one person's data using sliding windows"""
        
        person_id = person_data['person_id'].iloc[0]
        features_list = []
        
        # Sliding window approach
        start_idx = 0
        while start_idx + self.window_samples <= len(person_data):
            end_idx = start_idx + self.window_samples
            window_data = person_data.iloc[start_idx:end_idx]
            
            # Extract features for this window
            window_features = self._extract_window_features(window_data)
            window_features['person_id'] = person_id
            window_features['window_start'] = window_data['timestamp'].iloc[0]
            
            features_list.append(window_features)
            start_idx += self.step_size
            
        return features_list
    
    def _extract_window_features(self, window_data):
        """Extract all features from a single data window"""
        
        features = {}
        
        # Define sensor columns
        acc_cols = ['acc_x', 'acc_y', 'acc_z']
        gyro_cols = ['gyro_x', 'gyro_y', 'gyro_z']
        
        # 1. Statistical Features
        features.update(self._extract_statistical_features(window_data, acc_cols, 'acc'))
        features.update(self._extract_statistical_features(window_data, gyro_cols, 'gyro'))
        
        # 2. Frequency Domain Features
        features.update(self._extract_frequency_features(window_data, acc_cols, 'acc'))
        features.update(self._extract_frequency_features(window_data, gyro_cols, 'gyro'))
        
        # 3. Step Detection Features
        features.update(self._extract_step_features(window_data))
        
        # 4. Gait Cycle Features
        features.update(self._extract_gait_cycle_features(window_data))
        
        # 5. Signal Magnitude Features
        features.update(self._extract_magnitude_features(window_data))
        
        return features
    
    def _extract_statistical_features(self, data, columns, prefix):
        """Extract statistical features (mean, std, etc.) from sensor data"""
        
        features = {}
        
        for col in columns:
            signal_data = data[col].values
            
            # Basic statistics
            features[f'{prefix}_{col}_mean'] = np.mean(signal_data)
            features[f'{prefix}_{col}_std'] = np.std(signal_data)
            features[f'{prefix}_{col}_min'] = np.min(signal_data)
            features[f'{prefix}_{col}_max'] = np.max(signal_data)
            features[f'{prefix}_{col}_range'] = np.max(signal_data) - np.min(signal_data)
            
            # Advanced statistics
            features[f'{prefix}_{col}_skewness'] = skew(signal_data)
            features[f'{prefix}_{col}_kurtosis'] = kurtosis(signal_data)
            features[f'{prefix}_{col}_rms'] = np.sqrt(np.mean(signal_data**2))
            
            # Percentiles
            features[f'{prefix}_{col}_p25'] = np.percentile(signal_data, 25)
            features[f'{prefix}_{col}_p75'] = np.percentile(signal_data, 75)
            
        return features
    
    def _extract_frequency_features(self, data, columns, prefix):
        """Extract frequency domain features using FFT"""
        
        features = {}
        
        for col in columns:
            signal_data = data[col].values
            
            # Compute FFT
            fft_vals = np.fft.fft(signal_data)
            fft_freq = np.fft.fftfreq(len(signal_data), 1/self.sampling_rate)
            
            # Use only positive frequencies
            positive_freq_idx = fft_freq > 0
            fft_magnitude = np.abs(fft_vals[positive_freq_idx])
            fft_freq_pos = fft_freq[positive_freq_idx]
            
            # Dominant frequency (highest peak)
            dominant_freq_idx = np.argmax(fft_magnitude)
            features[f'{prefix}_{col}_dominant_freq'] = fft_freq_pos[dominant_freq_idx]
            
            # Spectral energy in different bands
            # Low frequency band (0.5-2 Hz) - typical walking frequencies
            low_band = (fft_freq_pos >= 0.5) & (fft_freq_pos <= 2.0)
            features[f'{prefix}_{col}_energy_low'] = np.sum(fft_magnitude[low_band]**2)
            
            # Medium frequency band (2-5 Hz)
            med_band = (fft_freq_pos > 2.0) & (fft_freq_pos <= 5.0)
            features[f'{prefix}_{col}_energy_med'] = np.sum(fft_magnitude[med_band]**2)
            
            # Spectral centroid (weighted average of frequencies)
            if np.sum(fft_magnitude) > 0:
                features[f'{prefix}_{col}_spectral_centroid'] = np.sum(fft_freq_pos * fft_magnitude) / np.sum(fft_magnitude)
            else:
                features[f'{prefix}_{col}_spectral_centroid'] = 0
                
        return features
    
    def _extract_step_features(self, data):
        """Extract step-related features from accelerometer data"""
        
        features = {}
        
        # Use vertical acceleration (acc_z) for step detection
        # Remove gravity component first
        acc_z_normalized = data['acc_z'].values - np.mean(data['acc_z'].values)
        
        # Find peaks (steps)
        # Use a reasonable height threshold and minimum distance between steps
        min_step_distance = int(0.3 * self.sampling_rate)  # Minimum 0.3 seconds between steps
        peaks, peak_properties = find_peaks(
            acc_z_normalized, 
            height=0.5,  # Minimum height
            distance=min_step_distance
        )
        
        # Step counting
        features['step_count'] = len(peaks)
        features['step_frequency'] = len(peaks) / self.window_size  # steps per second
        
        # Step regularity
        if len(peaks) > 2:
            step_intervals = np.diff(peaks) / self.sampling_rate  # Convert to seconds
            features['step_interval_mean'] = np.mean(step_intervals)
            features['step_interval_std'] = np.std(step_intervals)
            features['step_regularity'] = 1 / (1 + np.std(step_intervals))  # Higher = more regular
        else:
            features['step_interval_mean'] = 0
            features['step_interval_std'] = 0
            features['step_regularity'] = 0
            
        return features
    
    def _extract_gait_cycle_features(self, data):
        """Extract gait cycle characteristics"""
        
        features = {}
        
        # Calculate signal magnitude vector (SMV) - overall movement intensity
        acc_smv = np.sqrt(data['acc_x']**2 + data['acc_y']**2 + data['acc_z']**2)
        gyro_smv = np.sqrt(data['gyro_x']**2 + data['gyro_y']**2 + data['gyro_z']**2)
        
        features['acc_smv_mean'] = np.mean(acc_smv)
        features['acc_smv_std'] = np.std(acc_smv)
        features['gyro_smv_mean'] = np.mean(gyro_smv)
        features['gyro_smv_std'] = np.std(gyro_smv)
        
        # Stride-related features
        # Use autocorrelation to find periodic patterns
        acc_y_autocorr = np.correlate(data['acc_y'], data['acc_y'], mode='full')
        autocorr_center = len(acc_y_autocorr) // 2
        
        # Look for secondary peak in autocorrelation (indicates stride period)
        search_range = autocorr_center + int(0.5 * self.sampling_rate)  # Start searching after 0.5 seconds
        if search_range < len(acc_y_autocorr):
            secondary_peak_idx = np.argmax(acc_y_autocorr[search_range:search_range + int(1.5 * self.sampling_rate)])
            stride_period_samples = search_range - autocorr_center + secondary_peak_idx
            features['stride_time'] = stride_period_samples / self.sampling_rate
        else:
            features['stride_time'] = 0
        
        return features
    
    def _extract_magnitude_features(self, data):
        """Extract features from signal magnitudes and cross-correlations"""
        
        features = {}
        
        # Cross-correlation between axes (coordination features)
        features['acc_xy_corr'] = np.corrcoef(data['acc_x'], data['acc_y'])[0, 1]
        features['acc_xz_corr'] = np.corrcoef(data['acc_x'], data['acc_z'])[0, 1]
        features['acc_yz_corr'] = np.corrcoef(data['acc_y'], data['acc_z'])[0, 1]
        
        # Handle NaN correlations (can happen with very small variations)
        for key in ['acc_xy_corr', 'acc_xz_corr', 'acc_yz_corr']:
            if np.isnan(features[key]):
                features[key] = 0
        
        # Energy ratios between different axes
        acc_x_energy = np.sum(data['acc_x']**2)
        acc_y_energy = np.sum(data['acc_y']**2)
        acc_z_energy = np.sum(data['acc_z']**2)
        total_acc_energy = acc_x_energy + acc_y_energy + acc_z_energy
        
        if total_acc_energy > 0:
            features['acc_x_energy_ratio'] = acc_x_energy / total_acc_energy
            features['acc_y_energy_ratio'] = acc_y_energy / total_acc_energy
            features['acc_z_energy_ratio'] = acc_z_energy / total_acc_energy
        else:
            features['acc_x_energy_ratio'] = 0.33
            features['acc_y_energy_ratio'] = 0.33
            features['acc_z_energy_ratio'] = 0.33
        
        return features
    
    def visualize_features(self, features_df, max_people=3):
        """Visualize key features for different people"""
        
        # Select a few key features for visualization
        key_features = [
            'step_frequency', 'step_regularity', 'acc_smv_mean', 
            'acc_acc_y_dominant_freq', 'stride_time', 'acc_acc_z_std'
        ]
        
        # Filter features that actually exist in the dataframe
        available_features = [f for f in key_features if f in features_df.columns]
        
        if not available_features:
            print("❌ No key features found for visualization")
            return
        
        people = sorted(features_df['person_id'].unique())[:max_people]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, feature in enumerate(available_features[:6]):  # Max 6 plots
            ax = axes[i]
            
            for person_id in people:
                person_data = features_df[features_df['person_id'] == person_id]
                ax.hist(person_data[feature], alpha=0.6, label=f'Person {person_id}', bins=15)
            
            ax.set_title(f'{feature}')
            ax.set_xlabel('Feature Value')
            ax.set_ylabel('Frequency')
            ax.legend()
        
        # Hide unused subplots
        for i in range(len(available_features), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.suptitle('Feature Distributions by Person', y=1.02, fontsize=16)
        plt.show()
        
        return fig

# Demo function
def main():
    """Demo the feature extraction process"""
    
    print("🔍 Gait Feature Extraction Demo")
    print("=" * 40)
    
    # Load simulated data
    try:
        data = pd.read_csv('../data/simulated_gait_data.csv')
        print(f"✅ Loaded data: {len(data)} samples from {len(data['person_id'].unique())} people")
    except FileNotFoundError:
        print("❌ Data file not found. Please run data_simulator.py first!")
        return
    
    # Create feature extractor
    extractor = GaitFeatureExtractor(
        window_size=2.0,    # 2-second windows
        overlap=0.5,        # 50% overlap
        sampling_rate=100   # 100 Hz
    )
    
    # Extract features
    print("\n🔧 Extracting features...")
    features_df = extractor.extract_features_from_data(data)
    
    # Show feature summary
    print(f"\n📊 Feature Summary:")
    print(f"   - Total features per window: {len(features_df.columns) - 2}")  # Exclude person_id and window_start
    print(f"   - Total feature windows: {len(features_df)}")
    print(f"   - People represented: {sorted(features_df['person_id'].unique())}")
    
    # Show some example features
    print(f"\n🔍 Example features (first 5):")
    feature_cols = [col for col in features_df.columns if col not in ['person_id', 'window_start']]
    for col in feature_cols[:5]:
        print(f"   - {col}: {features_df[col].mean():.3f} ± {features_df[col].std():.3f}")
    
    # Save features
    features_df.to_csv('../data/extracted_features.csv', index=False)
    print(f"\n💾 Saved features to ../data/extracted_features.csv")
    
    # Visualize key features
    print("\n📊 Visualizing feature distributions...")
    extractor.visualize_features(features_df)
    
    print("\n✅ Feature extraction completed!")
    print("Next step: Train a machine learning model with these features")

if __name__ == "__main__":
    main()