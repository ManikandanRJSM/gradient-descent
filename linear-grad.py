import numpy as np

learning_rate = 0.01 #since we are using simple ML
weight = 0.43 #np.random.randn()
max_iter = 1000


#Preparing test-data without bias : since data jumps smoothly +100
X_train = np.array([1, 2, 3, 4]) # represents kg of apples
Y_train = np.array([100, 200, 300, 400]) # represents price of apples - lables

for i in range(max_iter):

    prediction = weight*X_train

    loss = np.mean((prediction - Y_train)**2) # Loss = (prediction - Y_train)**2 --> loss should be always positive:
    # Derivative of loss dl/dw
    gradient = 2*(prediction - Y_train)*X_train # if gradient is negative increase the weight if its positive decrease the weight
    
    mean_gradient = np.mean(gradient) # calculate mean of gradient since there are batch of gradients

    #New weight = old weight - (learn rate * mean_gradient)
    weight = weight - (learning_rate * mean_gradient)

    if i % 100 == 0:
        print(f"Round {i}: W={weight:.2f} Loss={loss:.2f}")

    if loss < 0.0001:
        print(f"\nStopped early at Round {i}!")
        break

print(f"\nLearned W = {weight:.2f}")