"""
Quick test to verify your setup is working correctly
"""

def test_imports():
    """Test if all required libraries are installed"""
    
    print("🧪 Testing library imports...")
    
    try:
        import pandas as pd
        print("✅ pandas imported successfully")
        
        import numpy as np
        print("✅ numpy imported successfully")
        
        import matplotlib.pyplot as plt
        print("✅ matplotlib imported successfully")
        
        import sklearn
        print("✅ scikit-learn imported successfully")
        
        import tensorflow as tf
        print("✅ tensorflow imported successfully")
        
        print("\n🎉 All libraries imported successfully!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def test_basic_functionality():
    """Test basic data operations"""
    
    print("\n🔧 Testing basic functionality...")
    
    # Create sample data
    data = {
        'x': [1, 2, 3, 4, 5],
        'y': [2, 4, 6, 8, 10]
    }
    
    df = pd.DataFrame(data)
    print("✅ Created pandas DataFrame")
    
    # Basic operations
    mean_x = df['x'].mean()
    print(f"✅ Calculated mean: {mean_x}")
    
    # NumPy operations
    arr = np.array([1, 2, 3, 4, 5])
    print(f"✅ NumPy array operations: sum = {np.sum(arr)}")
    
    print("✅ Basic functionality test passed!")

if __name__ == "__main__":
    print("🚀 Gait Authentication Project Setup Test")
    print("=" * 50)
    
    # Test imports
    if test_imports():
        test_basic_functionality()
        
        print("\n🎯 Your environment is ready!")
        print("Next steps:")
        print("1. Run 'python src/data_simulator.py' to generate sample data")
        print("2. Start working on feature extraction")
        print("3. Build your first ML model")
    else:
        print("\n❌ Please fix the import errors first")