import numpy as np

def tanh(x):
    return np.tanh(x)

# Inputs
x1 = 0.6
x2 = -0.3

# Random weights in [-0.5, 0.5]
w1 = np.random.uniform(-0.5, 0.5)
w2 = np.random.uniform(-0.5, 0.5)
w3 = np.random.uniform(-0.5, 0.5)

# Biases
b1 = 0.5
b2 = 0.7

# Hidden layer
hidden_input = w1 * x1 + w2 * x2 + b1
hidden_output = tanh(hidden_input)

# Output layer
final_input = w3 * hidden_output + b2
final_output = tanh(final_input)

print("Network Output:", final_output)