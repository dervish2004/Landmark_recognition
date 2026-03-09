import unittest
import os
import numpy as np
from src.preprocess import load_and_preprocess

class TestLandmarkApp(unittest.TestCase):
    def test_image_preprocessing_shape(self):
        """Ensure the preprocessor forces the 321x321 shape required by the model."""
        # Create a dummy image path
        test_dir = "./data"
        images = [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith(('.jpg', '.jpeg'))]
        
        if images:
            processed = load_and_preprocess([images[0]])
            self.assertEqual(processed.shape, (1, 321, 321, 3))
            print("\n✅ Test Passed: Preprocessor output shape is correct (321, 321, 3)")

    def test_data_folder_exists(self):
        """Ensure the data folder is present for users."""
        self.assertTrue(os.path.exists("./data"))
        print("✅ Test Passed: Data directory found.")

if __name__ == "__main__":
    unittest.main()