# Neural Network Clothes Drawing Classifier

This project implements a simple **educational drawing application** that helps users—especially children—learn to **recognize and draw different types of clothes**.  
The program asks the user to draw a specific clothing item (e.g., “Draw a T-shirt!”), and after the drawing is completed, a trained neural network (NN) evaluates it:

- ✅ If the NN classifies the drawing as the correct clothing item, the app displays a success message.  
- ❌ If not, the app identifies which clothing item the user **most likely** drew.

This project combines **machine learning (Fashion-MNIST dataset)** with a **pygame-based interactive interface**.

---

## How It Works

The neural network is trained on the **Fashion-MNIST** dataset, which contains:
- **60,000 training examples**
- **10,000 testing examples**
- Each example is a **28×28 grayscale image** of a clothing item (10 categories total).

The network architecture:
- Input layer: 784 neurons (28×28)
- Hidden layers: [256, 128, 64]
- Output layer: 10 neurons (one per clothing class)
- Activation functions: ReLU + Softmax
- Loss: Cross-entropy
- Optimizer: Simple SGD

During training (`train.py`), the network learns to classify clothes with around **88% test accuracy**.  
After training, the model weights are saved in `model.pkl`.  
During gameplay (`drawing.py`), the trained NN classifies what the player has drawn.

---

## Project Structure

| File | Description |
|------|--------------|
| **`data.py`** | Loads and preprocesses the Fashion-MNIST dataset from binary `.ubyte` files. Normalizes image values between 0 and 1.|
| **`model.py`** | Defines a simple fully connected neural network using NumPy. Implements forward and backward propagation, weight updates, and saving functionality.|
| **`train.py`** | Trains the neural network using Fashion-MNIST. Performs mini-batch gradient descent for 25 epochs and saves trained parameters (`model.pkl`).|
| **`test.py`** | Evaluates model accuracy on both training and testing datasets. Reports per-class accuracy, confusion matrix, and confidence calibration. |
| **`drawing.py`** | Pygame-based GUI that asks the user to draw a clothing item. After drawing, it feeds the drawing into the trained neural network to determine correctness. |
| **`model.pkl`** | (Optional) Saved model weights and biases for fast loading without retraining. |

---