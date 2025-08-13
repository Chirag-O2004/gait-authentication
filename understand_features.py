"""
Understanding Gait Features
This script explains what each feature means in simple terms
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def explain_gait_features():
    """Explain what each type of feature represents"""
    
    print("🧠 Understanding Gait Features")
    print("=" * 50)
    
    explanations = {
        "Statistical Features": {
            "mean": "Average value - tells us the baseline of movement",
            "std": "Standard deviation - how much the signal varies (shaky vs smooth walking)",
            "min/max": "Extreme values - shows the range of movement",
            "skewness": "How asymmetric the movement is",
            "kurtosis": "How 'peaky' the signal is (sharp vs smooth changes)",
            "rms": "Root mean square - overall energy/intensity of movement"
        },
        
        "Frequency Features": {
            "dominant_freq": "Main walking rhythm (steps per second)",
            "energy_low": "Energy in walking frequency range (0.5-2 Hz)",
            "energy_med": "Energy in higher frequencies (2-5 Hz) - arm swing, etc.",
            "spectral_centroid": "Where most of the signal energy is concentrated"
        },
        
        "Step Features": {
            "step_count": "Number of steps taken in the time window",
            "step_frequency": "Steps per second - walking speed indicator",
            "step_interval_mean": "Average time between steps",
            "step_regularity": "How consistent the stepping rhythm is"
        },
        
        "Gait Cycle Features": {
            "acc_smv_mean": "Signal Magnitude Vector - overall movement intensity",
            "stride_time": "Time for one complete gait cycle (left step + right step)",
            "acc_xy_corr": "Correlation between forward-back and side-to-side movement"
        },
        
        "Personal Characteristics These Capture": {
            "Walking Speed": "step_frequency, acc_smv_mean",
            "Stride Length": "stride_time, acc_x_energy_ratio", 
            "Balance/Stability": "acc_y_std, step_regularity",
            "Arm Swing": "gyro_z_std, energy_med",
            "Walking Rhythm": "dominant_freq, step_interval_std",
            "Body Movement Style": "acc_smv_std, correlation features"
        }
    }
    
    for category, features in explanations.items():
        print(f"\n📋 {category}:")
        print("-" * len(category))
        for feature, explanation in features.items():
            print(f"  • {feature:20} → {explanation}")

def analyze_feature_importance():
    """Show which features are most useful for identifying people"""
    
    print("\n🎯 Most Important Features for Person Identification:")
    print("=" * 60)
    
    # Try to load extracted features if available
    try:
        features_df = pd.read_csv('../data/extracted_features.csv')
        
        # Calculate how much each feature varies between people vs within people
        feature_cols = [col for col in features_df.columns if col not in ['person_id', 'window_start']]
        
        importance_scores = {}
        
        for feature in feature_cols[:10]:  # Analyze first 10 features
            # Between-person variance vs within-person variance
            between_var = 0
            within_var = 0
            
            people = features_df['person_id'].unique()
            overall_mean = features_df[feature].mean()
            
            for person in people:
                person_data = features_df[features_df['person_id'] == person][feature]
                person_mean = person_data.mean()
                
                # Between-person variance (how different are people's means?)
                between_var += (person_mean - overall_mean) ** 2
                
                # Within-person variance (how consistent is each person?)
                within_var += np.sum((person_data - person_mean) ** 2)
            
            # Fisher ratio: higher = better for classification
            if within_var > 0:
                importance_scores[feature] = between_var / within_var
            else:
                importance_scores[feature] = 0
        
        # Sort by importance
        sorted_features = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
        
        print("🏆 Top Features for Person Identification:")
        for i, (feature, score) in enumerate(sorted_features[:5], 1):
            print(f"   {i}. {feature:30} (score: {score:.3f})")
        
        # Visualize top features
        if len(sorted_features) > 0:
            visualize_top_features(features_df, [f[0] for f in sorted_features[:4]])
            
    except FileNotFoundError:
        print("   ❌ No extracted features found. Run feature extraction first!")

def visualize_top_features(features_df, top_features):
    """Visualize the most discriminative features"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    people = sorted(features_df['person_id'].unique())
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    for i, feature in enumerate(top_features):
        ax = axes[i]
        
        for j, person_id in enumerate(people):
            person_data = features_df[features_df['person_id'] == person_id]
            ax.scatter(person_data.index, person_data[feature], 
                      alpha=0.6, label=f'Person {person_id}', 
                      color=colors[j % len(colors)], s=30)
        
        ax.set_title(f'{feature}')
        ax.set_ylabel('Feature Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.suptitle('Most Discriminative Features by Person', y=1.02, fontsize=14)
    plt.show()

def simple_feature_demo():
    """Show a simple example of how features differentiate people"""
    
    print("\n🧪 Simple Feature Example:")
    print("=" * 30)
    
    # Simulate simple walking data for explanation
    import numpy as np
    
    # Person A: Fast walker, regular steps
    person_a_steps = np.array([1.0, 2.1, 3.0, 4.1, 5.0])  # Regular intervals ~1 sec
    person_a_freq = len(person_a_steps) / 5.0  # 1 step per second
    person_a_regularity = 1 / (1 + np.std(np.diff(person_a_steps)))
    
    # Person B: Slower walker, irregular steps  
    person_b_steps = np.array([1.0, 2.5, 4.2, 6.0, 8.1])  # Irregular intervals
    person_b_freq = len(person_b_steps) / 8.1
    person_b_regularity = 1 / (1 + np.std(np.diff(person_b_steps)))
    
    print(f"Person A (fast, regular):")
    print(f"  - Step frequency: {person_a_freq:.2f} steps/sec")
    print(f"  - Regularity score: {person_a_regularity:.2f}")
    
    print(f"\nPerson B (slower, irregular):")
    print(f"  - Step frequency: {person_b_freq:.2f} steps/sec") 
    print(f"  - Regularity score: {person_b_regularity:.2f}")
    
    print(f"\n💡 The algorithm can distinguish these people because:")
    print(f"   - Person A walks {person_a_freq/person_b_freq:.1f}x faster")
    print(f"   - Person A is {person_a_regularity/person_b_regularity:.1f}x more regular")

if __name__ == "__main__":
    explain_gait_features()
    simple_feature_demo()
    analyze_feature_importance()
    
    print("\n✅ Now you understand what gait features represent!")
    print("🎯 Next: Train a machine learning model to recognize people using these features")