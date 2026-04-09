# Crop-Disease-Detection-
Farmers often face losses due to crop diseases. An AI system can analyze images of crops and detect diseases at an early stage.
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

#  SUPPRESS WARNINGS (To keep the terminal clean)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

#  STABLE IMPORTS (Fixes yellow underline issues in VS Code)
keras = tf.keras
image = keras.preprocessing.image
load_model = keras.models.load_model


# Ensure 'crop_disease_model.h5' is in the same folder as this script
model = load_model('crop_disease_model.h5')

# Update this with the path of an image you want the AI to identify
test_image_path = r'C:\Users\LENOVO\Downloads\archive\plantvillage dataset\color\Apple___Black_rot\f8a5bc70-61d0-42fa-b82d-9d480b0fbe2a___JR_FrgE.S 3093.JPG'
def predict_disease(img_path):
    # Load image and resize to 150x150 (must match training size)
    img = image.load_img(img_path, target_size=(150, 150))
    
    # Convert image to numerical array and normalize (0 to 1 range)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    # Perform the prediction
    predictions = model.predict(img_array)
    
    # Get the index of the class with the highest probability
    class_index = np.argmax(predictions)
    
    # Define labels based on your folder structure (Alphabetical Order)
    categories = [
        "Apple Black Rot", 
        "Apple Cedar Rust", 
        "Apple Healthy", 
        "Potato Early Blight", 
        "Potato Late Blight", 
        "Potato Healthy"
    ]
    
    return categories[class_index]

# EXECUTE PREDICTION
if __name__ == "__main__":
    try:
        print("\nAnalyzing Image...")
        result = predict_disease(test_image_path)
        print("-" * 30)
        print(f"FINAL PREDICTION: {result}")
        print("-" * 30)
        
        img = mpimg.imread(test_image_path)
        plt.imshow(img)
        plt.title(f"AI Prediction: {result}")
        plt.axis('off')
        plt.show()
    except Exception as e:
        print(f"Error: {e}. Please check your image path.")
