import tarfile
import os
import tensorflow as tf
import keras

def extract_model(tar_path: str, extract_dir: str = "./models/extracted") -> str:
    """Extracts the model only if the extracted folder doesn't exist."""
    os.makedirs(extract_dir, exist_ok=True)
    
    # Check if already extracted
    for root, dirs, files in os.walk(extract_dir):
        if "saved_model.pb" in files:
            return root

    print(f"--- Extracting archive: {tar_path} ---")
    with tarfile.open(tar_path, "r:*") as tar:
        tar.extractall(path=extract_dir)
    
    for root, dirs, files in os.walk(extract_dir):
        if "saved_model.pb" in files:
            return root
    raise FileNotFoundError("Could not find saved_model.pb")

def load_pretrained_model(model_path: str):
    """Loads the SavedModel with the strict 321x321 shape."""
    print(f"--- Initializing TFSMLayer (321x321) from {model_path} ---")
    
    # Define input placeholder with the resolution the model demanded
    inputs = keras.Input(shape=(321, 321, 3))
    
    # Wrap the legacy model
    tfs_layer = keras.layers.TFSMLayer(model_path, call_endpoint='default')
    
    # Connect and build
    outputs = tfs_layer(inputs)
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    print("--- Model successfully loaded ---")
    return model