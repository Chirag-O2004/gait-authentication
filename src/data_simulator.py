"""
Gait Data Simulator
This script generates synthetic walking data to understand gait patterns
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class GaitDataSimulator:
    def __init__(self):
        """Initialize the gait data simulator"""
        self.sampling_rate = 100  # 100 Hz (samples per second)
        
    def generate_walking_data(self, person_id, duration_seconds=10, walking_speed='normal'):
        """
        Generate synthetic accelerometer and gyroscope data for a person walking
        
        Args:
            person_id (int): Unique identifier for the person (1, 2, 3, etc.)
            duration_seconds (int): How long the walking sample should be
            walking_speed (str): 'slow', 'normal', or 'fast'
        
        Returns:
            pandas.DataFrame: Simulated sensor data
        """
        
        # Calculate number of samples
        num_samples = duration_seconds * self.sampling_rate
        time_array = np.linspace(0, duration_seconds, num_samples)
        
        # Each person has unique walking characteristics
        person_characteristics = self._get_person_characteristics(person_id, walking_speed)
        
        # Generate accelerometer data (measures linear acceleration)
        acc_x, acc_y, acc_z = self._generate_accelerometer_data(
            time_array, person_characteristics
        )
        
        # Generate gyroscope data (measures rotational movement)
        gyro_x, gyro_y, gyro_z = self._generate_gyroscope_data(
            time_array, person_characteristics
        )
        
        # Create DataFrame
        data = pd.DataFrame({
            'timestamp': time_array,
            'acc_x': acc_x,      # Forward/backward acceleration
            'acc_y': acc_y,      # Left/right acceleration  
            'acc_z': acc_z,      # Up/down acceleration
            'gyro_x': gyro_x,    # Rotation around x-axis
            'gyro_y': gyro_y,    # Rotation around y-axis
            'gyro_z': gyro_z,    # Rotation around z-axis
            'person_id': person_id,
            'walking_speed': walking_speed
        })
        
        return data
    
    def _get_person_characteristics(self, person_id, walking_speed):
        """Define unique characteristics for each person"""
        
        # Base characteristics that vary per person
        np.random.seed(person_id * 42)  # Consistent randomness per person
        
        base_step_freq = np.random.uniform(1.4, 2.2)  # Steps per second
        stride_length = np.random.uniform(0.6, 1.0)   # Stride variation
        arm_swing = np.random.uniform(0.3, 0.7)       # Arm movement intensity
        balance_variation = np.random.uniform(0.1, 0.4)  # How much they sway
        
        # Adjust for walking speed
        speed_multipliers = {
            'slow': 0.7,
            'normal': 1.0, 
            'fast': 1.4
        }
        
        multiplier = speed_multipliers.get(walking_speed, 1.0)
        
        return {
            'step_frequency': base_step_freq * multiplier,
            'stride_length': stride_length * multiplier,
            'arm_swing': arm_swing,
            'balance_variation': balance_variation,
            'noise_level': np.random.uniform(0.05, 0.15)
        }
    
    def _generate_accelerometer_data(self, time_array, characteristics):
        """Generate realistic accelerometer data"""
        
        step_freq = characteristics['step_frequency']
        stride_len = characteristics['stride_length'] 
        balance_var = characteristics['balance_variation']
        noise_level = characteristics['noise_level']
        
        # X-axis: Forward/backward movement (walking direction)
        acc_x = (
            stride_len * np.sin(2 * np.pi * step_freq * time_array) +
            0.3 * np.sin(4 * np.pi * step_freq * time_array) +  # Double step harmonic
            np.random.normal(0, noise_level, len(time_array))
        )
        
        # Y-axis: Side-to-side movement (left/right sway)
        acc_y = (
            balance_var * np.sin(2 * np.pi * step_freq * time_array + np.pi/4) +
            0.2 * np.sin(6 * np.pi * step_freq * time_array) +  # Higher frequency sway
            np.random.normal(0, noise_level * 0.7, len(time_array))
        )
        
        # Z-axis: Vertical movement (up/down bouncing) + gravity
        gravity = 9.81  # Earth's gravity
        acc_z = (
            gravity +  # Constant gravity
            0.8 * np.sin(4 * np.pi * step_freq * time_array) +  # Vertical bouncing (twice per step)
            0.3 * np.cos(2 * np.pi * step_freq * time_array) +  # Walking rhythm
            np.random.normal(0, noise_level, len(time_array))
        )
        
        return acc_x, acc_y, acc_z
    
    def _generate_gyroscope_data(self, time_array, characteristics):
        """Generate realistic gyroscope data"""
        
        step_freq = characteristics['step_frequency']
        arm_swing = characteristics['arm_swing']
        balance_var = characteristics['balance_variation']
        noise_level = characteristics['noise_level']
        
        # Gyroscope measures rotation rates (degrees per second or rad/s)
        
        # X-axis rotation: Forward/backward tilt
        gyro_x = (
            balance_var * 0.5 * np.sin(2 * np.pi * step_freq * time_array + np.pi/3) +
            np.random.normal(0, noise_level * 0.3, len(time_array))
        )
        
        # Y-axis rotation: Left/right tilt  
        gyro_y = (
            balance_var * 0.4 * np.cos(2 * np.pi * step_freq * time_array) +
            np.random.normal(0, noise_level * 0.3, len(time_array))
        )
        
        # Z-axis rotation: Twisting motion
        gyro_z = (
            arm_swing * 0.3 * np.sin(4 * np.pi * step_freq * time_array + np.pi/2) +
            np.random.normal(0, noise_level * 0.2, len(time_array))
        )
        
        return gyro_x, gyro_y, gyro_z
    
    def visualize_data(self, data, title="Walking Data Visualization"):
        """Create plots to visualize the generated walking data"""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f"{title} - Person {data['person_id'].iloc[0]}", fontsize=16)
        
        time = data['timestamp']
        
        # Accelerometer plots
        axes[0, 0].plot(time, data['acc_x'])
        axes[0, 0].set_title('Accelerometer X (Forward/Backward)')
        axes[0, 0].set_ylabel('Acceleration (m/s²)')
        
        axes[0, 1].plot(time, data['acc_y'])
        axes[0, 1].set_title('Accelerometer Y (Left/Right)')
        axes[0, 1].set_ylabel('Acceleration (m/s²)')
        
        axes[0, 2].plot(time, data['acc_z'])
        axes[0, 2].set_title('Accelerometer Z (Up/Down)')
        axes[0, 2].set_ylabel('Acceleration (m/s²)')
        
        # Gyroscope plots
        axes[1, 0].plot(time, data['gyro_x'])
        axes[1, 0].set_title('Gyroscope X (Pitch)')
        axes[1, 0].set_ylabel('Angular Velocity (rad/s)')
        axes[1, 0].set_xlabel('Time (seconds)')
        
        axes[1, 1].plot(time, data['gyro_y'])
        axes[1, 1].set_title('Gyroscope Y (Roll)')
        axes[1, 1].set_ylabel('Angular Velocity (rad/s)')
        axes[1, 1].set_xlabel('Time (seconds)')
        
        axes[1, 2].plot(time, data['gyro_z'])
        axes[1, 2].set_title('Gyroscope Z (Yaw)')
        axes[1, 2].set_ylabel('Angular Velocity (rad/s)')
        axes[1, 2].set_xlabel('Time (seconds)')
        
        plt.tight_layout()
        plt.show()
        
        return fig

# Demo function to test the simulator
def main():
    """Demo function to test the data simulator"""
    
    print("🚶‍♀️ Gait Data Simulator Demo")
    print("=" * 40)
    
    # Create simulator
    simulator = GaitDataSimulator()
    
    # Generate data for 3 different people
    people_data = []
    
    for person_id in range(1, 4):
        print(f"Generating data for Person {person_id}...")
        
        # Generate normal walking data
        person_data = simulator.generate_walking_data(
            person_id=person_id,
            duration_seconds=5,
            walking_speed='normal'
        )
        
        people_data.append(person_data)
        
        # Show basic statistics
        print(f"  - Generated {len(person_data)} samples")
        print(f"  - Step frequency: {person_data['acc_y'].std():.2f}")
        print(f"  - Data range: {person_data['timestamp'].min():.1f}s to {person_data['timestamp'].max():.1f}s")
        
    # Visualize data for Person 1
    print("\n📊 Visualizing data for Person 1...")
    simulator.visualize_data(people_data[0], "Sample Walking Pattern")
    
    # Save data to CSV
    print("\n💾 Saving data...")
    combined_data = pd.concat(people_data, ignore_index=True)
    combined_data.to_csv('C:/Users/chira/OneDrive/Desktop/data/simulated_gait_data.csv', index=False)
    print(f"Saved {len(combined_data)} samples to C:/Users/chira/OneDrive/Desktop/data/simulated_gait_data.csv")

    
    print("\n✅ Demo completed successfully!")
    print("Next step: Run feature extraction on this data")

if __name__ == "__main__":
    main()