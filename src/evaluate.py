import numpy as np

def evaluate_model(model, X_test, y_true):
    """
    Compares predictions against ground truth labels.
    y_true should be a 1D array of Landmark IDs.
    """
    print("--- Evaluating Model Accuracy ---")
    
    # Get predictions
    raw_preds = model.predict(X_test)
    if isinstance(raw_preds, dict):
        key = list(raw_preds.keys())[0]
        predictions = raw_preds[key]
    else:
        predictions = raw_preds

    # Convert predictions to class IDs
    y_pred = np.argmax(predictions, axis=1)
    
    # Calculate accuracy
    # y_true might be one-hot encoded; if so, convert it back to IDs
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
        
    accuracy = np.mean(y_pred == y_true)
    
    print(f"Evaluation Complete. Accuracy: {accuracy:.2%}")
    return accuracy