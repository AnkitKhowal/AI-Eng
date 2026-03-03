# Week 1 Day 1

# Part 1: Introduction & Structure

### Perceptron

The idea of neural networks originates from perceptrons used in the early 1950s.

![Perceptron](https://i.ibb.co/MyYjM37N/perceptron.png)

Networks composed of perceptrons where outputs from one layer feed into the next are called feedforward neural networks.

While perceptrons were limited to linear decision boundaries, modern neural networks use multiple layers and non-linear activation functions to learn complex patterns.

### Problem Statement

*Given an image which with a handwritten number, how do you identify the number?*

It's simple for us because we've seen numbers all our lives. But how do *WE* identify them? Sure we've seen them all our lives but how does our brain see them? 

We know what strokes 2's have, it has a little horizontal line as a base & a slight curved S shaped line. So it must be a 2.

**How can we make a computer learn this?**

*Visual Pattern Recognition* is a hard program to write on the computer if not for neural networks.

Simple intuitions about how we recognize shapes - **"a 9 has a loop at the top, and a vertical stroke in the bottom right"** - turn out to be not so simple to express to a computer.

When you try to make such rules precise it doesn't work.

Idea is:
- Take a large number of handwritten digits (training data)  
- Develop system that learns from this (infer rules for recognizing handwritten digits) 
- Test on new image and see how well it predicts.

Try to think about this in a smarter way.

### Framework 
- Each image is *28 * 28* pixels (which can be represented as numbers)
- Each of these pixels has a *weight* value attached to it which indicates how much those pixels matter.
    - *Example:* in a '2' only pixels containing horizontal line as a base and a S shaped curve pixels will matter, all other pixels are just dead weight.
    - Large values of weights indicates that it matters a lot. By varying the weights and the threshold, we can get different models of decision-making.
- Somehow make sure all these images learn some underlying pattern and are able to recognise what the image is saying.
    - This happens via some trial and error, predicting some jargon at first (known as the *forward pass*) 
    - Then hopefully minimising that error and making some sense out of it (known as the *backward pass*)
- Given a new image, how well can the neural network predict what number this image is?


### Basics Revisited

- **Neuron**: Thing that holds a number between 0-1 i.e activation value (0-1, grayscale, white numbers : 1, black numbers : 0)
- **Activation Functions**: Introduce non-linearity (why we need non-linearity? discussed in week 0) in data otherwise every data is just a bunch of matrix multiplications on other layers  
    - *Examples:* Sigmoid, tanh, ReLU (more on these later, just think of them as math functions which transforms your data x into f(x))
- **Weights**: Determine the strength of connections.
- **Biases**: Shift activations to improve flexibility.

### **Bias and Weights Explained**

Bias and weights are the building blocks of neural networks. Let’s break them down:

#### **Bias: The Intercept**

Bias is like the intercept in the equation of a line \(y = mx + c\). It shifts the output up or down, even when the inputs are zero. Without bias, the output is forced to be zero when all inputs are zero, which limits the flexibility of the model.

Mathematically:
$$
\text{output} = \sum_{i=1}^{n} w_i x_i + b
$$


Here, \(b\) (bias) ensures that the neuron’s “neutral” point can shift up or down, allowing the model to better fit the data.

Think of bias as the constant $c$ in $y = mx + c$. Without $c$, all lines must pass through the origin (0, 0). With $c$, you can move the line up or down, giving the model more flexibility.

Without bias, zero input forces zero output.

Bias is just a number added all the time, even when the inputs are zero, so the neuron’s “neutral” point can shift up or down.


#### **Weights: The Slope**

The weights tell you how important the corresponding input is to the network. Initially they are all random, during training they are learnt so once inference happens, the correct prediction has the most 'important' weight.

Weights determine the strength of the connection between inputs and outputs. They act like the slope \(m\) in \(y = mx + c\), controlling how much influence each input $x_i$ has on the output.

Large weights amplify the importance of certain inputs, while small weights reduce their impact. By adjusting weights during training, the model learns which inputs matter most for making accurate predictions.

### Neural Network Structure

- Input : 784 neurons → Output : 10 neurons (Probability of number being that number (0 to 9))
- In between hidden layers → activation of first layer determines activation of second layer and so on... Just how neurons in our brain work.

**Visually:**

![Neural Network](https://i.ibb.co/RGjGVsjF/nn.png)
![Neural Network2](https://i.ibb.co/HDtj57cf/neural-Network-Photo.png)


Training data for the network will consist of many 28 * 28 pixel images of scanned handwritten digits, and so the input layer contains **784=28×28 neurons.**

The input pixels are greyscale, with a value of **0.0** representing **white**, a value of **1.0** representing **black**, and in between values representing gradually darkening shades of **grey.**

The second layer of the network is a *hidden layer*. We denote the number of neurons in this hidden layer by n, and we'll experiment with different values for n. The example shown illustrates a small hidden layer, containing just n=15 neurons.

The output layer of the network contains 10 neurons. If the first neuron fires (i.e., has an output = digit 0) which indicates that network thinks the digit is a 0. If the second neuron fires then that will indicate that the network thinks the digit is a 1. And so on. 

You’ll notice how in these drawings each neuron from one layer is connected to each neuron of the next with a little line. 

This is meant to indicate how the activation of each neuron in one layer, the little number inside it, has some influence on the activation of each neuron in the next layer.

**However, not all these connections are equal. Determining how strong these connections are is really the heart of how a neural network operates.**

### Neural Network Setup

- Think about any math problem, y = x (we usually solve for x, y is known to us)
- Any ML problem involves some sort of y = mx + c (slope equation of a line) where we already have y (output) and x (our sample training data), we just need to find m (slope or weights) and c (intercept or bias) so that we can fit a model to our input and get some meaningful data / insights from it.

Question:  What happens in one layer?

- First layer weights to next layer neuron : $w_i$
- Inputs of first layer neurons : $x_i$

- Calculate slope line for all, y = mx + c = $sum(w_i*x_i + bi)$ ($x_i$ is replaced by $a_i$ here after 'activating' all inputs $x_i$)

Weights tell you what pixel pattern this neuron in the second layer is picking up on, and the bias tells you how big that weighted sum needs to be before the neuron gets meaningfully active.

Basic equation → y = mx + c translates to $y = sum(weights * activations + bias)$ for all neurons
    also this y is just a bunch of random numbers, they don't make sense, we need to squash this data into a range so that we truly can find some meaning to these. That's where activation functions come in.

A lot of functions can do this, one of them is sigmoid which is just a fancy name for a function that translates any real-valued number to a value between 0 and 1.

You put this $sum(weights * activations + bias) = z$ into the sigmoid activation function = $sigmoid(z)$

Once again:
- Input : 28 * 28 = 784 neurons, Let's say I have 10 neurons in second layer.
- Total : 784 (input) * 10 (neurons in second layer weights) + 10 (bias) * 10 + 10 (2nd layer) * 10 (last layer) ~ *8000* total weights and biases that can be tweaked and turned on or off per your choice.

Learning: Finding right weights and bias (so that our network learns underlying patterns of these numbers (i.e strokes))


The equation for a single neuron's output, often written as:
$\\\sigma(\\\sum_i a_i w_i + b)
$can be cumbersome to write, especially for entire layers. We can use the tools of linear algebra—vectors and matrices—to express this much more cleanly.


### Representing Layers with Vectors and Matrices

- **Activations (\(a\))**: The outputs from a previous layer can be represented as a single column vector:

$$ a = \begin{bmatrix} a_0 \\ a_1 \\ a_2 \\ \vdots \\ a_n \end{bmatrix} $$

- **Weights (\(W\))**: All the weights connecting the previous layer to the current layer can be organized into a single matrix:

$$

W =
\begin{bmatrix}
w_{0,0} & w_{0,1} & \dots  & w_{0,n} \\
w_{1,0} & w_{1,1} & \dots  & w_{1,n} \\
\vdots  & \vdots  & \ddots & \vdots  \\
w_{k,0} & w_{k,1} & \dots  & w_{k,n}
\end{bmatrix}

$$

  Here, $w_{j,i}$ is the weight connecting the $i$-th neuron of the previous layer to the $j$-th neuron of the current layer.

- **Biases (\(b\))**: The biases for each neuron in the current layer can be represented as a column vector:

$$ b = \begin{bmatrix} b_0 \\ b_1 \\ b_2 \\ \vdots \\ b_k \end{bmatrix} $$

Using this notation, the calculation for the pre-activation values $z$ of an entire layer becomes a matrix-vector operation:

$$ z = W a + b $$

Finally, to get the output activations of the current layer, we apply the sigmoid function $\\\sigma$ element-wise:

$$ a' = \sigma(z) = \begin{bmatrix} \sigma(z_0) \\ \sigma(z_1) \\ \sigma(z_2) \\ \vdots \\ \sigma(z_k) \end{bmatrix} $$

Neuron is just a function that takes output of all neurons in prevs layer and spits out number between 0-1.

No one uses sigmoid anymore.

They use $\\\text{ReLU}(a) = \max(0, a)$ (if any input is negative → make it 0, otherwise → let it be)

Why is this the case? The problem is that the sigmoid function becomes super flat at the extremes, when the weighted sum being passed in has a large magnitude

So wiggling the weights always gives useful feedback about how the network should change. 

This makes the training process much faster and more efficient, especially as there are more layers involved, which is where the “deep” in “deep learning” comes from.

What we’ll do is assign a weight to each of the connections between our neuron and the neurons from the first layer, these weights are just random numbers (for now)

**Each weight is an indication of how its neuron in the first layer is correlated with this new neuron in the second layer.**

If the neuron in the first layer is on, then a positive weight suggests that the neuron in the second layer should also be on, and a negative weight suggests that the neuron in the second layer should be off.

So to actually compute the value of this second-layer neuron, you take all the activations from the neurons in the first layer, and compute their weighted sum.

Something like this:

$w1a1 + w2a2 + w3a3 + w4a4 + ... + wn * an$

The expression `w1a1 + w2a2 + w3a3 + w4a4 + ... + wn * an` represents a **weighted sum**. 

Here are two common and more formal ways to write this using mathematical notation:

This is the most direct way to represent a sum of a sequence of terms.

#### Writing in summation form

$$ \sum_{i=1}^{n} w_i a_i $$

* **$\\\sum$** is the Greek letter Sigma, which means "sum up."
* **$i = 1$** below the Sigma indicates that the sum starts with the index $i$ equal to 1.
* **$n$** above the Sigma indicates that the sum ends when the index $i$ reaches $n$.
* **$w_i a_i$** is the expression for each term in the sum.

This notation compactly says: "Sum the product of $w_i$ and $a_i$ for all integer values of $i$ from 1 to $n$."

#### Writing in linear algebra (standard form)

In linear algebra, this operation is known as the **dot product** of two vectors. This notation is extremely common in machine learning because it's how these operations are implemented efficiently in libraries like NumPy and PyTorch.

First, we define a **weight vector** \(W\) and an **activation (or input) vector** \(a\):

$$ W = \begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_n \end{bmatrix}, \quad a = \begin{bmatrix} a_1 \\ a_2 \\ \vdots \\ a_n \end{bmatrix} $$

The weighted sum can then be written as the dot product $W \cdot a$, or more commonly in machine learning literature, as a matrix multiplication involving a transpose:

$$ W^T a $$


* **$W^T$** is the **transpose** of the vector $W$, which turns the column vector into a row vector: $[w_1, w_2, \dots, w_n]$.
* When you multiply the row vector $W^T$ by the column vector $a$, you get the exact same weighted sum:

$$ W^T a = [w_1, w_2, \dots, w_n] \begin{bmatrix} a_1 \\ a_2 \\ \vdots \\ a_n \end{bmatrix} = w_1 a_1 + w_2 a_2 + \dots + w_n a_n $$


> So maybe first layer picks up on the edges → Second layer picks up on the patterns → Final layer actually knows what number we have as input.

![Image](https://i.ibb.co/JR08Y0Nv/Screenshot-2025-06-12-at-1-41-02-PM.png)

*So how does it learn? Whole point of training the model is that it can make the error as minimum as possible → How does it do that?*

### Defining the error

How does a computer define error? Especially in a machine learning model. 

There are multiple error functions but the basic premise we need to understand this is:
$$ {error} = \hat{y} - y $$

where,

- $\\\hat{y}$ = what our neural network predicts.
- $y$ =  the actual number recognised from the image correctly

![Image2](https://i.ibb.co/n8B7zn1m/Screenshot-2025-06-12-at-1-40-46-PM.png)

Our job is to make these the same, which means make error as minimum as possible.

How do you make a function as minimum as possible? Put on yo thinking caps its **calculus** time.

---

# Part 2: Gradient Descent

## Basics of Optimisation

- For a deep learning problem, we will usually define a loss function first. Once we have the loss function, we can use an optimization algorithm in attempt to minimize the loss. In optimization, a loss function is often referred to as the objective function of the optimization problem. By tradition and convention most optimization algorithms are concerned with minimization.
 

## Gradient Descent

- Goal is to reduce value of loss / objective function.
- Gradient descent in one dimension is an excellent example to explain why the gradient descent algorithm may reduce the value of the objective function. 
- Loss (let's take Mean Square Error)

## Simplest GD

- Function: y = f(x^2) # x = 0 is the solution to minimise f(x), let's confirm this

```python
def f(x):  # Objective function
    return x ** 2

def f_grad(x):  # Gradient (derivative) of the objective function
    return 2 * x

# using x = 10 as initial value and assume learning_rate = 0.2 (steps taken in the opposite direction of gradient each time function updates), iterating it 10 times we can see x approaches optimal solution.

def gd(learning_rate, f_grad):
    x = 10.0
    results = [x]
    for i in range(10):
        x -= learning_rate * f_grad(x)
        results.append(float(x))
    print(f'epoch 10, x: {x:f}')
    return results

results = gd(0.2, f_grad) # epoch 10, x: 0.060466

```

## Results

![plotX](pictures/plot_x^2.png)

## On learning rate

- If we use a learning rate that is too small, it will cause x to update very slowly. requiring more iterations to reach the local minima. 
- Taking learning_rate = 0.05, we get **x = 3.48 on the 10th epoch** meaning we need a lot more for it to reach 0

> Learning rates matter. Too large and we diverge, too small and we do not make progress.

- Gradient descent can get stuck in local minima.
- In high dimensions adjusting the learning rate is complicated.

- Conversely, if we use an excessively high learning rate, we cannot guarantee that the iteration of x will be able to lower the value of f(x)
- When we set the learning rate = 1.1, x overshoots he optimal solution x = 0 and diverges, **epoch 10, x: 61.917364**

Hence we need to set the learning rate appropriately, 0.01 is considered a safe number.

> But what if we want learning rate to be a lot in the beginning (when the ball is on top of the hill going down) and then as it reaches down we want it to be less so it slowly goes to the minimum point... How do we give the ball 'momentum' and control it? That's what adaptive learning rate functions do. Will see that later.


Now that we have looked for single variable change, let's look at Multivariate Gradient Descent because there will always be multiple parameters in neural networks (weights and biases)

```python
def gd(x, y, weights, bias):
    learning_rate = 0.01 # amount of steps the function takes to reach a global minima (this is static for now, we'll see adaptive learning_rates in the future)
    y_hat = x * weights + bias # y = mx + c (this is also known as the forward pass -> x.linear() in torch)
    loss = (y - y_hat) ** 2 # MSE loss, why squared? because values can be negative and we don't want that. 
    

    # Partial derivatives (to compute minima of loss function wrt to multiple parameters)
    # also known as backpropagation (loss.backward() in torch)
    d_weight = 2 * (y - y_hat) * x 
    d_bias = 2 * (y - y_hat)
    
    # upgradation (also known as optimiser.step() in torch)
    weights = weights - learning_rate * d_weight
    bias = bias - learning_rate * d_bias

    return weights, bias, loss

# same but in pytorch

import torch

# parameters
weight = torch.tensor(1.0, requires_grad=True)
 bias = torch.tensor(0.0, requires_grad=True)

lr = 0.01

# data
x = torch.tensor(2.0)
y = torch.tensor(4.0)   # target

y_hat = x * weight + bias   
loss = (y_hat - y) ** 2     

loss.backward()                # computes gradients via autograd

with torch.no_grad():
    weight -= lr * weight.grad
    bias -= lr * bias.grad

    # important: clear gradients
    weight.grad.zero_()
    bias.grad.zero_()


# same but in torch using torch.nn and torch.optim so you don't have to manually write loss and forward pass and update weights
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(1, 1, bias=True)
optimiser = optim.SGD(model.parameters(), lr=0.01)
loss = nn.MSELoss()
x = torch.tensor([[2.0]])
y = torch.tensor([[4.0]])

# forward
y_hat = model(x)
loss = criterion(y_hat, y)

# backward
optimizer.zero_grad() # clear gradients (most important step so no residual is left from previous calculations)
loss.backward()
optimizer.step()
```

```text
w ─┐
   ├─ (*) ──┐
x ─┘        ├─ (+) ── ŷ ── (- y) ── (²) ── loss
b ──────────┘

Autograd (pytorch) simply walks this graph backwards and remembers it (this way you don't have to manually calculate gradients each time)
```


## Gradient Descent (Detailed Explanation)

One solution is to have random weights at first → calculate error → tweak weights and calculate error again (Expensive, takes too much time to do this for all neurons and layers)

Error is basically predicted_output (y') - actual_output (y) and 

- $y' = \text{output} = w_1 x_1 + w_2 x_2 + \dots + b$

So y' depends on weights and biases which means the loss is dependent on weights and biases (parameters of the curve to be precise)

This means our loss is a function of paramters → hence called **loss function.**
So we need to find configuration of these parameters to figure the minimum loss.

Plugging the coefficients obtained by minimising the loss function into curve equation gives us best description of the data.

How do we find these configurations? More imporantly how do we find minimum loss of a function? We derivate it (if you don't know this kys #2)

We can keep iteratively change the knob of weights/biases one at a time to see whether the resulting curve is a better fit (This is bad. Slow. It does work though)


**How can we be more intelligent?**

Calculus. Since these are curves, they follow the property of diffrentiability which allows us to get the optimised knob settings much better.  

Computer tells us which direction to change the knob and by how much.

We are essentially asking the computer to predict the future and estimate the effect of knob adjustments on the loss function without doing trial & error.


### Revisiting the setup

Neural Network

- Input: 784 numbers / pixels
- Output: 10 numbers
- Parameters: 8000 weights / biases

Initialise weights and bias randomly.
$$ \text{Loss} = (\text{Predicted} - \text{Actual})^2 $$

In expanded form

$$ C = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2 $$

**Why do we square it?** We take average of this cost function and sometimes average might have positive and negative values which cancel out giving the illusion that cost function is minimum when it's actually not. Hence the square.

- Assume we send an image of '9'
- Error is large when network doesn't seem to know what it's doing and small when it's close to 9.

Furthermore, the cost $C(w, b)$ becomes small, $C(w,b) ≈ 0$ precisely when $\\\hat{y} = y$ for all inputs x.

- Input : The number 9
- Output: Grey and White colors on multiple neurons (1-9)


Aim of our training algorithm will be to minimize the cost $C(w,b)$ as a function of the weights and biases. 

Gradient descent helps neural networks learn by iteratively updating weights and biases to minimize the cost function:

$$ \mathbf{W} \leftarrow \mathbf{W} - \eta \frac{\partial C}{\partial \mathbf{W}}, \quad \mathbf{b} \leftarrow \mathbf{b} - \eta \frac{\partial C}{\partial \mathbf{b}} $$
We'll talk more about this in a while. 


---

### Tuning Knobs to Minimize Loss

- Imagine your model has one “knob” (parameter) $w$. 
- Turning that knob up or down changes your model’s prediction—and thus the **loss**. 
- Our goal is to find the setting of $w$ that makes the loss as small as possible.

Taking only one parameter : weights for now (let's say bias is fixed)

#### Plotting Loss vs. $(w)$

- **Horizontal axis** ($x$) = parameter $w$  
- **Vertical axis** ($y$) = loss $L(w)$

This plot is a curve $y=L(w)$. We want the **minimum point** on that curve.

![Plot](https://i.ibb.co/bgFrWDMB/Screenshot-2025-06-12-at-10-48-36-AM.png)

#### The Derivative

The **derivative** at a point tells us the instantaneous slope of the curve:

$$ \frac{dL}{dw} \ = \lim_{\Delta w \to 0} \frac{L(w + \Delta w) - L(w)}{\Delta w} $$

- If $\tfrac{dL}{dw} > 0$, the curve is rising as we move right (loss increases if $w$ increases).  
- If $\tfrac{dL}{dw} < 0$, the curve is falling as we move right (loss decreases if $w$ increases).

### Ball on a Hill  

Picture a ball sitting on the curve. The derivative is “which way is downhill?”  

- If slope positive, the ball rolls left (decrease $w$).  
- If slope negative, the ball rolls right (increase $w$).

Gradient gives the direction of steepest ascend. 
So to minimise the function → take steps in the opposite direction.

#### The Update Rule

We take a small step **opposite** the slope:

$$ w \leftarrow
 w - \underbrace{\eta}_{\text{learning rate}}
 \frac{dL}{dw} $$

- $\eta$ controls the step size.

- We repeat: compute slope, step downhill, repeat… until the slope is (nearly) zero.

### Same but for two variables k1 and k2 (weights and bias in our case)

How do we measure change with respect to multi variables? Multi variate calculus (no shit)

Partial Derivatives : only focus on the term wrt which you're differentiating, treat everything else like a constant. 

Now suppose we have **two knobs** $(k_1, k_2)$. 

We measure how the loss changes if we wiggle one parameter at a time:

$$ \frac{\partial L}{\partial k_1}
\quad \text{and} \quad
\frac{\partial L}{\partial k_2} $$

- $\tfrac{\partial L}{\partial k_1}$ = rate of change if we nudge $k_1$ while keeping $k_2$ fixed.  
- $\tfrac{\partial L}{\partial k_2}$ = rate of change if we nudge $k_2$ while keeping $k_1$ fixed.

#### The Gradient Vector

Collect these partials into the **gradient**:

$$ \nabla L = 
\begin{bmatrix}
  \dfrac{\partial L}{\partial k_1} \\
  \dfrac{\partial L}{\partial k_2}
\end{bmatrix}
$$

- This points in the direction of **steepest ascent** on the loss surface.  
- To go **downhill**, we move in the **opposite** direction.

#### Updating again

$$ \begin{bmatrix} k_1 \\ k_2 \end{bmatrix}
\leftarrow
\begin{bmatrix} k_1 \\ k_2 \end{bmatrix}
- \eta\\ \nabla L
= 
\begin{bmatrix}
  k_1 \\
  k_2
\end{bmatrix}
- \eta\ 
\begin{bmatrix}
  \tfrac{\partial L}{\partial k_1} \\\
  \tfrac{\partial L}{\partial k_2}
\end{bmatrix}
$$

And in **$n$-dimensional** parameter space $\mathbf{k}=(k_1,\dots,k_n)$:


$$ \mathbf{k} \leftarrow \mathbf{k} - \eta\ \nabla L(\mathbf{k}), \quad \nabla L(\mathbf{k}) = \begin{bmatrix}
  \dfrac{\partial L}{\partial k_1} \\\
  \vdots \\\
  \dfrac{\partial L}{\partial k_n}
\end{bmatrix}
$$

Continuing with our *ball rolling* example:

- **Draw the hill**: Visualize loss as a surface over your parameters.  
- **Find the slope**: Compute (partial) derivatives—these tell you “uphill” vs. “downhill.”  
- **Step downhill**: Update each parameter by subtracting a fraction (learning rate) of its derivative.  
- **Iterate**: Keep repeating until you reach a flat spot (derivative ≈ 0), i.e. a **minimum**.

> Gradient descent is simply “roll the ball downhill, one small step at a time.” 

We can figure out the slope directly & the direction we need to adjust our weight without going all the way back to our neural network and calculating. Pretty cool.

**Question:** How do we change these weights and biases so it makes it better? 

**Answer:** Shift inputs to the left if slope is positive, shift inputs to right is slope is negative. 

Input in this case are the parameters of the cost function (weights and bias)

If you keep repeating → Approach local minimum of the function (ball rolling down a hill : lowest point)

![Bowl](https://i.ibb.co/Kp2Cdd6s/bowl.png)

**We need to reach the bottom of the bowl.**

- Randomly choose starting point for a ball (imaginary) then simulate the motion of ball as it's rolled down.
- We can do this by computing derivatives of cost function wrt parameters (weights and bias) : those derivatives would tell us everything about the local shape of the valley, therefore how our ball should roll.
- What law or laws of motion could we pick that would make it so the ball always rolled to the bottom of the valley?
where η is a small, positive parameter (known as the learning rate).

The learning rate $\eta$ is a parameter in neural networks that controls the size of the steps taken during gradient descent to minimize the loss function. It determines how much the weights and biases are updated in each iteration based on the computed gradients 

Use case? Controls Step Size: The learning rate determines how large the updates to the weights and biases are. A larger learning rate results in bigger steps, while a smaller learning rate results in smaller steps.

A small learning rate ensures stable convergence, while a large learning rate can cause the model to overshoot the minimum.

Gradient Descent can be viewed as a way of taking small steps in the direction which does the most to immediately decrease Cost/Loss function.

What we did was evaluate the slope/gradeint of the hillside as we looked in different directions while standing at the edge of a terrace and then took the steepest path down each time.

**This is gradient descent. An algorithm use to compute the minimum of the cost function.**

Which direction decreases C(weights, bias) most quickly?

Gradient/Derivative of function gives you direction of steepest increase (which dirn should you step to increase function most quickly)

Taking negative of gradient gives you direction of step which decreases function most quickly : **WHAT WE WANT**

This can be visuallied using the ball rolling diagram, draw a few slopes on the curve, 

- if you're on the left : you need to move right to reach the bottom
- if you're on the right : you need to move left to reach the bottom

![Image3](https://i.ibb.co/d4pwBVXy/Screenshot-2025-06-12-at-1-38-10-PM.png)

*Algorithm:*

- Compute G(Cost Function) (G is gradient)
- Take small step in the opposite direction of gradient : -Gradient(C) direction.
- Repeat.

```python
def gradient_descent_pure_python(learning_rate=0.1, num_iterations=100):
    """
    Minimizes the function f(x) = x^2 using gradient descent.
    The derivative f'(x) = 2x.
    """
    weight = 10.0  # Initial guess for x

    print(f"Starting x: {x}, f(x): {weight**2:.4f}")

    for i in range(num_iterations):
        gradient = 2 * weight # x^2 derivative is 2x if you don't know this kys #2

        # Update weight by moving in the negative direction of the gradient
        weight = weight - learning_rate * gradient

        if (i + 1) % 10 == 0 or i == 0:
            print(
                f"Iteration {i+1}: x = {weight:.4f}, f(x) = {weight**2:.4f}, "
                f"Gradient = {gradient:.4f}"
            )

    print(f"\nOptimization finished. Minimum found at x = {weight:.4f}")
    print(f"Minimum function value f(x) = {weight**2:.4f}")
```

**Output**

```text
smol@samit ~  > python3 a.py
Starting x: 10.0, f(x): 100.0000
Iteration 1: x = 8.0000, f(x) = 64.0000, Gradient = 20.0000
Iteration 10: x = 1.0737, f(x) = 1.1529, Gradient = 2.6844
Iteration 20: x = 0.1153, f(x) = 0.0133, Gradient = 0.2882
Iteration 30: x = 0.0124, f(x) = 0.0002, Gradient = 0.0309
Iteration 40: x = 0.0013, f(x) = 0.0000, Gradient = 0.0033
Iteration 50: x = 0.0001, f(x) = 0.0000, Gradient = 0.0004
Iteration 60: x = 0.0000, f(x) = 0.0000, Gradient = 0.0000
Iteration 70: x = 0.0000, f(x) = 0.0000, Gradient = 0.0000
Iteration 80: x = 0.0000, f(x) = 0.0000, Gradient = 0.0000
Iteration 90: x = 0.0000, f(x) = 0.0000, Gradient = 0.0000
Iteration 100: x = 0.0000, f(x) = 0.0000, Gradient = 0.0000
Optimization finished. Minimum found at x = 0.0000
Minimum function value f(x) = 0.0000
```

As you can clearly tell, the minimum of $f(x) = x^2$ is at x = 0, f(x) = 0 and that is what the output represents also.

Here we only optimised weights because that was the only parameter, in our original equation of line we have 2 parameters : weights and biases, need to optimise both.

How do you diffrentiate a function and find it's minimum wrt 2 parameters? **Partial derivatives BAM.** 

Usually we use learning rate = 0.1 or 0.01 (So we take small steps and not move too fast (we might miss the bottom of the bowl and directly jump to the other side))

Each component of the negative gradient vector tells us two things-:

- The sign, of course, tells us whether the corresponding component of the input vector should be nudged up or down. 
- The relative magnitudes of the components in this gradient tells us which of those changes matters more.


---

# Part 3: Optimization Algorithms

## SGD

Gradient Descent (GD) uses the entire dataset for each parameter update (takes all data points, calculates mean and then takes step accordingly) making it slow but stable, while Stochastic Gradient Descent (SGD) uses just one random sample (or a small subset, Mini-Batch Gradient Descent (what we use in production)) and generalises to entire dataset, leading to faster but noisier updates, making it ideal for large datasets where GD is too costly

![problem](pictures/problem_gd.png)

- Stochastic gradient descent (SGD) reduces computational cost at each iteration. 
- At each iteration of stochastic gradient descent, we uniformly sample an index i belongs to {1,,,n} for data examples at random, and compute the gradient and update x (x = x - learning_rate * gradient_of_function)
- We can see that the computational cost for each iteration drops from O(n) to constant O(1)
- This means that, on average, the stochastic gradient is a good estimate of the gradient.

```python
def f(x1, x2):  # Objective function
    return x1 ** 2 + 2 * x2 ** 2

def f_grad(x1, x2):  # Gradient of the objective function
    return 2 * x1, 4 * x2

def sgd(x1, x2, s1, s2, f_grad):
    g1, g2 = f_grad(x1, x2)
    # Simulate noisy gradient
    g1 += torch.normal(0.0, 1, (1,)).item()
    g2 += torch.normal(0.0, 1, (1,)).item()
    eta_t = eta * lr() 
    return (x1 - eta_t * g1, x2 - eta_t * g2, 0, 0)

def constant_lr():
    return 1

eta = 0.1
lr = constant_lr  # Constant learning rate
d2l.show_trace_2d(f, d2l.train_2d(sgd, steps=50, f_grad=f_grad)) # epoch 50, x1: 0.225517, x2: -0.076646 (this doesn't work that well) 

```

- This leaves us with the only alternative: change the learning rate
- If we pick this too small, we will not make any meaningful progress initially. On the other hand, if we pick it too large, we will not get a good solution, as seen above. The only way to resolve these conflicting goals is to reduce the learning rate dynamically as optimization progresses.
- We need to figure out how rapidly learning_rate should decay. If it is too quick, we will stop optimizing prematurely. If we decrease it too slowly, we waste too much time on optimization

- Problems occur when the learning rate is too small or too large. In practice a suitable learning rate is often found only after multiple experiments.
- When there are more examples in the training dataset, it costs more to compute each iteration for gradient descent, so stochastic gradient descent is preferred in these cases.
- Gradient descent is not particularly data efficient whenever data is very similar. Stochastic gradient descent is not particularly computationally efficient since CPUs and GPUs cannot exploit the full power of vectorization. 

Problem : **How to improve GD?**

- Learning rate is too small hence can't jump over the bump so we need noise? Too little noise -> can't jump, too much -> oscillate.
- Minibatch GD:
  - Form of SGD
  - Each minibatch can be considered a sample drawn from the training set (where the training set is in turn a sample drawn from the population) 
  - Hence gradient is noisier (good: chance to escape local minima, bad: can lead to extensive osclillation)
  - Main adv: Convergence speed {we do forward and backward pass on each mini batch}

- To dampen the oscillations towards end of training, we can shrink the learning rate once we reach a certain point (can make it smoother) ; learning_rate decay.
  - If we decay LR too early -> we can stop network from learning

```python
# Exponential learning rate
def adjust_lr(optimiser, epoch, initial_lr, decay_rate):
    if not epoch % 10:
        lr = initial_lr * torch.exp(-decay_rate * epoch)
        for param_group in optimiser.param_groups:
            param_group['lr'] = lr

# call this function after every epoch
for epoch in range(num_epochs):
    for each mini_batch in mini_batches:
            # adjust learning rate

# in PyTorch
model = MLP(num_features = 28 * 28, num_hidden = 100, num_classes = 10)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1) 

for epoch in range(10):
    model.train()
    for batch_idx, (features, targets) in enumerate(train_loader):
        logits, probs = model(features) # forward
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward() # backprop
        optimizer.step() # update
    scheduler.step()
    model.eval()

```

More on optimisation.

- goal: minimise the loss function

- Naive Implementation

```python
import numpy as np
minLoss = float("inf")
BIG_NUM = 10000
for n in range(BIG_NUM):
    wk = np.random.randn(10,2073) * 0.0001 #random parameters
    loss = loss(x,y,w)
    if loss < minLoss:
	    minLoss = loss
	    min_w = w

# Accuracy: 16%
```

- Loss function is funciton of it's parameters (follow the slope of the curve of the loss function)
- We will find the gradient w.r.t to the positions at A and B, and intuitively we can see that B can be reached by B = A - learning_Rate * gradient_change(A)

```python
for epoch in range(epochs):
    predict = model(x)
    loss = LossFn(predict, ground_truth)
    w_grad, b_grad = gradient_change(loss)
    weights = weights - learning_rate * w_grad 
    bias = bias - learning_rate * w_bias
```

- Problem: if we have a lot of data points, loss function will be counted over whole dataset (just for 1 parameter update) (SLOW) 

- SGD: just work in batches
  - Divide our training data into sets of batches.
  - For each batch of data, find out predictions on data, find loss, calculate gradients, take a step in opposite direction of gradients to min(loss)


```python
import torch
model = MLP()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

for inp, labels in dataloader:
    optimizer.zero_grad() 
    preds = model(inp)
    loss  = L(preds, labels) 
    loss.backward() 
    optimizer.step()  # update (weights -= learning_rate * w_grad)
```

- Problem: if loss function has local minima, it won't have enough push to jump to the other side and escape the local minima, because the learning rate is fixed for all
- There is no push for specific types of input. If model prediction is to classify dog and cat, it has the same update rule for all dogs, cats, which can be problematic, some dogs might need bigger push (husky which looks like a wolf in certain cases but is a dog -> close)
- We need to add some push and some speed to our learning rate so it pushes out the local minima whenever required but also doesn't overshoot and reaches the global minima!!
- How to do this? Add speed / momentum
- The gradients are calculated from small batches so it has been noticed that they will have a considerable amount of noise in them as well

### Momentum

- Takes into account previous updates + stabalises SGD (making it less noisy)
- mass * velocity of an object. (in LLMs no mass but there is speed of updates)
- Goal: try to accelerate convergence by dampening oscillations using 'velocity' (speed of movement from previous updates)

![momentum](pictures/momentum.png)

- Helps with escaling local minima traps.

![trainingwithmomentum](pictures/training_with_momentum.png)
![withandwithoutmomentum](pictures/withandwithout.png)


## More on learning rate scheduler

- Most obviously the magnitude of the learning rate matters. If it is too large, optimization diverges, if it is too small, it takes too long to train or we end up with a suboptimal result

- One way of adjusting the learning rate is to set it explicitly at each step. This is conveniently achieved by the set_learning_rate method. We could adjust it downward after every epoch (or even after every minibatch), e.g., in a dynamic manner in response to how optimization is progressing.

```python
lr = 0.1
trainer.param_groups[0]["lr"] = lr
print(f'learning rate is now {trainer.param_groups[0]["lr"]:.2f}')
# learning rate is now 0.10

```

More generally we want to define a scheduler. When invoked with the number of updates it returns the appropriate value of the learning rate.
```python
class SquareRootScheduler:
    def __init__(self, lr=0.1):
        self.lr = lr

    def __call__(self, num_update):
        return self.lr * pow(num_update + 1.0, -0.5)

scheduler = SquareRootScheduler(lr=0.1)
d2l.plot(torch.arange(num_epochs), [scheduler(t) for t in range(num_epochs)])
```

- One of the best schedulers is Cosine Scheduler.
- It relies on the observation that we might not want to decrease the learning rate too drastically in the beginning and moreover, that we might want to “refine” the solution in the end using a very small learning rate. This results in a cosine-like schedule 

```python
num_epochs = 100
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
for epoch in range(num_epochs):
    train(...)
    validate(...)
    scheduler.step()
```


## How do add momentum?

Think of parameters as a point moving through the loss surface. Vanilla SGD is like repeatedly applying a small kick in the instantaneous negative-gradient direction. If gradients keep changing direction (noise or curvature), those kicks partially cancel → slow progress.

Momentum gives the optimizer inertia: it accumulates a velocity vector that averages recent gradients. That smooths noise, damps oscillations across high curvature directions, and accelerates movement along consistent directions (improves progress in flat directions).

Solution: SGD with momentum

- Gradient descent is a man walking down a hill. He follows the steepest path downwards; his progress is slow, but steady. Momentum is a heavy ball rolling down the same hill. The added inertia acts both as a smoother and an accelerator, dampening oscillations and causing us to barrel through narrow valleys, small humps and local minima.

- To us, momentum is something that speeds up our descent, as sometimes even SGD can take a lot of time to give us satisfactory results.

```text
velocity(time t = t+1) = momentum * velocity(time t=t) + gradient_change(param)
weights = weights - learning_rate * velocity(t+1)

Same as before, just gradient_change(param) has momentum added to it.
```

```python
velocity = 0 # this is not learnable, yet..
for epoch in range(epochs):
    for inp, labels in dataloder: 
        pred = model(inp)
        loss = LossFn(pred,labels)
        w_grad = gradient_change(loss)
        velocity = momentum * velocity + w_grad
        weights -= learning_rate * velocity
```

---

# Part 4: Neural Networks

## Basics of Neural Networks

### How to write and solve for Fashion / MNIST networks

```python
import torch
import matplotlib.pyplot as plt
from d2l import torch as d2l

# Need to map scalars -> probabilities
# In LLMs you have next word prediction but we need probability of which is
# going to be next word, and even with prob you need it in the range of 0-1
# (normalized). Hence we use softmax

# Given matrix X we can sum over all elements or elements in same axis (axis = row or column)

X = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(X.sum(0, keepdims=True)) # column sum
print(X.sum(1, keepdims=True)) # row sum
```

```text
tensor([[5., 7., 9.]])
tensor([[ 6.],
        [15.]])
```


Softmax has 3 steps

- Exponentiation of each term
- Sum over each row to compute normalization constant
- Division of each row by normalization constant ensuring result sums to 1

$$
\mathrm{softmax}(x_{ij})
=
\frac{\exp(x_{ij})}{\sum_{k} \exp(x_{ik})}
$$


For any input X, we turn each element into a nonnegative number. Each row sums up to 1, as is required for a probability


How to use this in a MNIST data setting. (MNIST class contains 10 digits
(0-9) and each image is 28*28 pixels -> flattening = vector of length 784)

Softmax -> number of outputs = number of classes. Network output dimension = 10
Weights = 784 * 10 matrix + 1 * 10 row vector for bias (y = mx + c)



## Using this

```python
import torch
from softmax import SoftmaxRegression
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt


def main():
    transform = transforms.ToTensor()

    train_ds = datasets.FashionMNIST( root="../data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST( root="../data", train=False, download=True, transform=transform)

    train_loader = DataLoader( train_ds, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader( test_ds, batch_size=256, shuffle=False, num_workers=0)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    model = SoftmaxRegression(784, 10, lr=0.1)
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    loss_history = []
    best_acc = 0.0
    best_state = None

    # train
    for epoch in range(10):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/10")
        for X, y in pbar:
            y_hat = model(X) # forward pass
            loss = model.loss(y_hat, y) # loss calc

            optimizer.zero_grad() # zero gradients before backward pass 
            loss.backward() # backward pass
            optimizer.step() # update parameters

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        # eval
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for X, y in test_loader:
                preds = model(X).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.numel()

        acc = correct / total
        print(
            f"Epoch {epoch+1}: avg loss = {avg_loss:.4f}, "
            f"test accuracy = {acc:.4f}"
        )

        # Save best model
        if acc > best_acc:
            best_acc = acc
            best_state = {
                "W": model.W.detach().clone(),
                "b": model.b.detach().clone(),
            }

    model.W.data = best_state["W"]
    model.b.data = best_state["b"]
    print(f"\nLoaded best model (test accuracy = {best_acc:.4f})")

    # Save
    torch.save(model.state_dict(), 'best_model.pth')
    # Load
    model.load_state_dict(torch.load('best_model.pth'))

    predict(model, test_loader, target=5, top_k=3)  # Sandal
    predict(model, test_loader, target=6, top_k=3)  # Shirt

    plt.figure(figsize=(7, 5))
    plt.plot(loss_history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training Loss Curve (Softmax Regression)")
    plt.grid(True)
    plt.show()


def predict(model, test_loader, target=5, top_k=3):
    model.eval()

    X, y = next(iter(test_loader))
    idx = (y == target).nonzero(as_tuple=True)[0][0]

    x_single = X[idx].unsqueeze(0)
    y_true = y[idx].item()

    with torch.no_grad():
        probs = model(x_single)              # logits
        probs = torch.softmax(probs, dim=1)  # convert to probabilities for display
        topk_probs, topk_idxs = torch.topk(probs, top_k)

    classes = [
        "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
    ]

    print("\nPrediction example")
    print("True:", classes[y_true])
    for i in range(top_k):
        cls = classes[topk_idxs[0, i]]
        p = topk_probs[0, i].item()
        print(f"Top-{i+1}: {cls} (p={p:.3f})")

    plt.imshow(x_single.squeeze(), cmap="gray")
    plt.title(f"True: {classes[y_true]}")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
```

```text
0 → T-shirt/top
1 → Trouser
2 → Pullover
3 → Dress
4 → Coat
5 → Sandal
6 → Shirt
7 → Sneaker
8 → Bag
9 → Ankle boot
image → model → probabilities → argmax → class id
image → flatten → linear → softmax → CE → SGD → predict
train → evaluate → select best → predict → visualize

Using device: mps
Epoch 1/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 184.80it/s, loss=0.5877]
Epoch 1: avg loss = 0.7853, test accuracy = 0.7842
Epoch 2/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 186.44it/s, loss=0.7257]
Epoch 2: avg loss = 0.5701, test accuracy = 0.8046
Epoch 3/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 186.61it/s, loss=0.4383]
Epoch 3: avg loss = 0.5252, test accuracy = 0.7977
Epoch 4/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 188.75it/s, loss=0.5124]
Epoch 4: avg loss = 0.5006, test accuracy = 0.8239
Epoch 5/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 180.28it/s, loss=0.4648]
Epoch 5: avg loss = 0.4858, test accuracy = 0.8204
Epoch 6/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 185.21it/s, loss=0.3694]
Epoch 6: avg loss = 0.4744, test accuracy = 0.8257
Epoch 7/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 188.32it/s, loss=0.4098]
Epoch 7: avg loss = 0.4646, test accuracy = 0.8268
Epoch 8/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 183.46it/s, loss=0.5852]
Epoch 8: avg loss = 0.4580, test accuracy = 0.7968
Epoch 9/10: 100%|█████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 184.24it/s, loss=0.5315]
Epoch 9: avg loss = 0.4520, test accuracy = 0.8277
Epoch 10/10: 100%|████████████████████████████████████████████████████████████████████| 235/235 [00:01<00:00, 186.96it/s, loss=0.5153]
Epoch 10: avg loss = 0.4469, test accuracy = 0.8325

Loaded best model (test accuracy = 0.8325)

Prediction example
True: Sandal
Top-1: Sandal (p=0.554)
Top-2: Sneaker (p=0.220)
Top-3: Bag (p=0.056)

Prediction example
True: Shirt
Top-1: Shirt (p=0.444)
Top-2: T-shirt/top (p=0.335)
Top-3: Pullover (p=0.128)
```

## Results

- Best model saved in best_model.pth
![training_curve](pictures/curve.png)
![predshirt](pictures/pred_shirt.png)
![predsandal](pictures/pred_sandal.png)


## MLP
![mlp](pictures/mlp.png)

```python
from softmax import SoftmaxRegression
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
from d2l import torch as d2l
from torch import nn

/*
- Multilayer Perceptron
- Forward, Backward, Graphs
- Numerical stability
- Generalization
- Dropout
- Prediction of housing
*/

> Now that we have learnt a single layer (MNIST fashion) classifier, how to extend to multiple layers (MLP)


- Problems with Linear:
What about classifying images of cats and dogs? Should increasing the intensity of the pixel at location (13, 17) always increase (or always decrease) the likelihood that the image depicts a dog? Reliance on a linear model corresponds to the implicit assumption that the only requirement for differentiating cats and dogs is to assess the brightness of individual pixels. This approach is doomed to fail in a world where inverting an image preserves the category.

With deep neural networks, we used observational data to jointly learn both a representation via hidden layers and a linear predictor that acts upon that representation.

We can overcome the limitations of linear models by incorporating one or more hidden layers. The easiest way to do this is to stack many fully connected layers on top of one another. Each layer feeds into the layer above it, until we generate outputs. 

L-1 Layers as representation and final layer as linear classifier

This MLP has four inputs, three outputs, and its hidden layer contains five hidden units. Since the input layer does not involve any calculations, producing outputs with this network requires implementing the computations for both the hidden and output layers; thus, the number of layers in this MLP is two. Note that both layers are fully connected. Every input influences every neuron in the hidden layer, and each of these in turn influences every neuron in the output layer.

From Linear to Nonlinear, what changes?

Before:
output = x * W + b

Now:
hidden = x * W1 + b1
output = hidden * W2 + b2

Our model now requires us to track and update additional sets of parameters.


Can collapse out the hidden layer computations into a single linear transformation from inputs to outputs. This is because the composition of two linear functions is itself a linear function. To introduce nonlinearity, we apply an activation function to the outputs of the hidden layer. This activation function is typically nonlinear, allowing the model to learn more complex functions.
O = (X * W1 + b1) * W2 + b2 

We need an activation function to introduce non-linearity. Which is applied to each hidden unit following the affine transformation. 
Various activation functions:

- Sigmoid
- Tanh
- ReLU (most common)
- Leaky ReLU
- Softmax (for multi-class classification)

```python
# ReLU
def relu(X):
    return torch.max(input=X, other=torch.tensor(0.0))

hidden = relu(x*W1 + b1)
output = hidden * W2 + b2
```

## More on Activation functions: 
Activation functions decide whether a neuron should be activated or not by calculating the weighted sum and further adding bias to it. They are differentiable operators for transforming input signals to outputs, while most of them add nonlinearity. 


### ReLU
Given an element x , the function is defined as the maximum of that element and 0

```python
RELU(x) = max(0, x)

can plot the curve
x = torch.arange(-8.0, 8.0, 0.1, requires_grad=True)
y = torch.relu(x)
d2l.plot(x.detach(), y.detach(), 'x', 'relu(x)', figsize=(5, 2.5))
```

ReLU function is not differentiable when the input takes value precisely equal to 0.

The reason for using ReLU is that its derivatives are particularly well behaved: either they vanish or they just let the argument through

### Sigmoid

The sigmoid function transforms those inputs whose values lie in the domain R , to outputs that lie on the interval (0, 1). For that reason, the sigmoid is often called a squashing function: it squashes any input in the range (-inf, inf) to some value in the range (0, 1):

```python
sigmoid(x) = 1 / (1 + exp(-x))

y = torch.sigmoid(x)
d2l.plot(x.detach(), y.detach(), 'x', 'sigmoid(x)', figsize=(5, 2.5))
```
![sigmoid](pictures/sigmoid.png)


## Implementation of MLP from scratch

```text
Fashion MNIST contained 10 classes: each image of 28*28 = 784 pixels flattened to vector of length 784
We choose layer widths to be divisible by powers of 2 for computational efficiency
Input layer: 784 neurons (flattened 28*28 image)
Hidden layer: 256 neurons (ReLU activation)
Output layer: 10 neurons (one for each class)
```

```python
class MLPScratch(d2l.Classifier):
    def __init__(self, number_inputs, number_hidden, number_outputs,
                 lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W1 = nn.Parameter(torch.randn(number_inputs, number_hidden) * sigma)
        self.b1 = nn.Parameter(torch.zeros(number_hidden))
        self.W2 = nn.Parameter(torch.randn(number_hidden, number_outputs) * sigma)
        self.b2 = nn.Parameter(torch.zeros(number_outputs)) 

    def relu(self, X):
        a = torch.zeros_like(X)
        return torch.max(X, a) 

    def forward(self, X):
        X = X.reshape((-1, self.number_inputs))
        X = X.to(next(self.parameters()).device)  # Move X to model's device
        H = self.relu(X @ self.W1 + self.b1)
        return (H @ self.W2 + self.b2)  # Return logits, not softmax

if __name__ == "__main__":
    # Set seeds for reproducibility
    torch.manual_seed(42)
    
    device = torch.device("cpu")  # Force CPU to avoid MPS bugs
    
    data = d2l.FashionMNIST(batch_size=256)
    model = MLPScratch(784, 256, 10, lr=0.1)
    model = model.to(device)
    
    trainer = d2l.Trainer(max_epochs=10)
    trainer.fit(model, data)  # Use d2l.Trainer for proper training (shows progress) 
    
    # Evaluation for MLP
    correct_mlp, total = 0, 0
    with torch.no_grad():
        for X, y in tqdm(data.get_dataloader(False), desc="Evaluating MLP"):
            X, y = X.to(device), y.to(device)
            preds = model(X).argmax(dim=1)
            correct_mlp += (preds == y).sum().item()
            total += y.shape[0]

    acc_mlp = correct_mlp / total
    print(f"MLP Test Accuracy: {acc_mlp:.4f}")
    
    # Prediction example for MLP
    X_sample, y_sample = next(iter(data.get_dataloader(False)))
    X_sample = X_sample[:5].to(device)
    preds = model(X_sample).argmax(dim=1)
    print(f"MLP Sample predictions: {preds}")
    
    # Now train and evaluate SoftmaxRegression (single-layer) for comparison
    print("\nTraining SoftmaxRegression (single-layer)...")
    model_single = SoftmaxRegression(784, 10, lr=0.1)
    model_single = model_single.to(device)
    optimizer = torch.optim.SGD(model_single.parameters(), lr=0.1)
    
    # Training loop with tqdm
    for epoch in tqdm(range(10), desc="Training SoftmaxRegression"):
        for X, y in data.get_dataloader(True):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = model_single.loss(model_single(X), y)
            loss.backward()
            optimizer.step()
    
    # Evaluation for SoftmaxRegression
    correct_single, total = 0, 0
    with torch.no_grad():
        for X, y in tqdm(data.get_dataloader(False), desc="Evaluating SoftmaxRegression"):
            X, y = X.to(device), y.to(device)
            preds = model_single(X).argmax(dim=1)
            correct_single += (preds == y).sum().item()
            total += y.shape[0]

    acc_single = correct_single / total
    print(f"SoftmaxRegression Test Accuracy: {acc_single:.4f}")
    
    # Comparison
    print(f"\nComparison:")
    print(f"MLP Accuracy: {acc_mlp:.4f}")
    print(f"SoftmaxRegression Accuracy: {acc_single:.4f}")
    print(f"Difference: {acc_mlp - acc_single:.4f}")
```

--- 

Doing this a little better:

```python
class MLPScratch(d2l.Classifier):
    def __init__(self, number_inputs, number_hidden, number_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        # using fc layers instead of using nn.Parameters for each parameter
        self.fc1 = nn.Linear(number_inputs, number_hidden) 
        self.fc2 = nn.Linear(number_hidden, number_outputs)

    def forward(self, X):
        X = X.reshape(-1, self.number_inputs) # flatten
        H = torch.relu(self.fc1(X))
        return self.fc2(H)  # logits
```

Comparison:

- MLP Accuracy: 0.8355
- SoftmaxRegression Accuracy: 0.8312
- Difference: 0.0043

In this case the difference isn't a lot but usually for bigger datasets and more complex tasks the difference is more pronounced and MLP works way better in such cases.

Handles Non-Linearity: Single linear layers assume linear relationships between inputs and outputs, failing on tasks like image classification where features (e.g., pixel intensities) don't directly correlate linearly. MLP introduces non-linear activation functions (e.g., ReLU) after hidden layers, allowing it to model complex, non-linear patterns.

Learns Representations: Hidden layers act as feature extractors, transforming raw inputs into intermediate representations that capture hierarchical patterns (e.g., edges to shapes in images). This enables better generalization beyond simple linear mappings.

Increased Capacity: More parameters (weights and biases in multiple layers) allow the model to fit more intricate functions, reducing underfitting on complex datasets like FashionMNIST.


---

# Part 5: Backpropagation

What exactly is forward and backward passes.

- Forward Pass: Data flows through the network layer by layer, applying weights, biases, and activation functions to produce an output (predictions).
- Backward Pass: The network computes gradients of the loss with respect to each parameter using back propagation, allowing for parameter updates to minimize the loss.


Forward propagation (or forward pass) refers to the calculation and storage of intermediate variables (including outputs) for a neural network in order from the input layer to the output layer.

Step by Step:

Assume no bias.

```python
z = Wx
hidden = relu(z)  # activation function
output = W2 * hidden
```

Assuming loss function is l and example label is y we can calculate loss as:
loss = l(output, y)

Now that we have loss, how do we minimise this? Backward propagation (or backward pass) is the process of computing the gradients of the loss function with respect to each weight by applying the chain rule of calculus, moving backward from the output layer to the input layer. 


Calculating the gradient of neural network parameters. In short, the method traverses the network in reverse order, from the output to the input layer, according to the chain rule from calculus. The algorithm stores any intermediate variables (partial derivatives) required while calculating the gradient with respect to some parameters. 

$$
\textbf{Assume the functions:} \quad
Y = f(X), \quad Z = g(Y), \quad L = h(Z)
$$

$$
\textbf{By the chain rule:}
\quad
\frac{\partial Z}{\partial X}
=
\frac{\partial Z}{\partial Y}
\cdot
\frac{\partial Y}{\partial X}
$$

$$
\textbf{During the backward pass, we compute }
\frac{\partial L}{\partial W_2}
\text{ and }
\frac{\partial L}{\partial W_1}
\text{ using the chain rule:}
$$

$$
\begin{aligned}
1.\;& \frac{\partial L}{\partial \text{output}} \\[4pt]
2.\;& \frac{\partial L}{\partial \text{hidden}}
= \frac{\partial L}{\partial \text{output}}
\cdot
\frac{\partial \text{output}}{\partial \text{hidden}} \\[6pt]
3.\;& \frac{\partial L}{\partial W_2}
= \frac{\partial L}{\partial \text{output}}
\cdot
\frac{\partial \text{output}}{\partial W_2} \\[6pt]
4.\;& \frac{\partial L}{\partial W_1}
= \frac{\partial L}{\partial \text{hidden}}
\cdot
\frac{\partial \text{hidden}}{\partial W_1}
\end{aligned}
$$

This is done automatically by PyTorch when we call loss.backward()

You don't actually need to calculate the loss value itself to train. You just need its derivative. Why? Because that derivative tells us which direction to adjust our weights to make the loss smaller. It's like having a compass that points toward "better performance."

This is where calculus enters the picture. To make our model better, we need to figure out how changing each weight affects our loss.

$$
\begin{aligned}
X &\in \mathbb{R}^{N \times d} \quad &&\text{(input)} \\
W &\in \mathbb{R}^{k \times d} \quad &&\text{(weight matrix, initialized randomly)} \\
B &\in \mathbb{R}^{k} \quad &&\text{(bias)} \\[6pt]

Z &= X W^\top + B \\[8pt]

\frac{\partial \mathcal{L}}{\partial W}
&=
\frac{\partial \mathcal{L}}{\partial Z}
\cdot
\frac{\partial Z}{\partial W}
\end{aligned}
$$

So if there are multiple layers (Input -> Hidden -> Output) Only 1 extra layer here for example:
You need to figure out:

- How much loss changes wrt final activations (dLoss/dOutput)
- for dLoss/dOutput you gotta figure out how the output changes wrt activation -> dOutput/dZ
- for dOutput/dZ you gotta figure out how Z changes wrt it's parameters (Weights and Bias) hope you're catching onto the chain rule here
- then you compute dZ/dWeight and dZ/bias
- Repeat this for however many layers you have. 

Once we have all of these individual derivatives, we can multiply them together to find any derivative with respect of the loss

$$
\frac{\partial \mathcal{L}}{\partial W}
=
\frac{\partial \mathcal{L}}{\partial \text{Hidden}}
\cdot
\frac{\partial \text{Hidden}}{\partial Z}
\cdot
\frac{\partial Z}{\partial W}
$$

$$
\frac{\partial \mathcal{L}}{\partial B}
=
\frac{\partial \mathcal{L}}{\partial Z}
\cdot
\frac{\partial Z}{\partial B}
$$

$$
W \leftarrow W - \alpha \frac{\partial \mathcal{L}}{\partial W},
\qquad
B \leftarrow B - \alpha \frac{\partial \mathcal{L}}{\partial B}
$$

$$
\text{By updating } W \text{ and } B \text{ along the negative gradient direction,}
$$
$$
\text{we iteratively reduce } \mathcal{L} \text{ and move toward a local minimum.}
$$


![Backprop](pictures/nnBackprop.png)

During the forward pass, we want to apply biases and activations but skip computing loss or activation derivatives. When transitioning to the backward pass, all modules are engaged, but within the backward chain we only need to compute the activation derivative.

objective of backpropagation is to calculate the gradients of the loss function with respect to each weight by applying the chain rule of calculus, moving backward from the output layer to the input layer.
So here it'll be DL / DW2 and DL / DW1

**Backpropagation (efficiently calculating the gradients (derivatives) that Gradient Descent needs to update the weights of a neural network)**

It's just a fancy word for applying gradient descent multiple times efficiently.

## Backpropagation (Detailed)

*Not only do we have to find the error in the forward pass (when we go from input layer -> hidden layer -> output layer) but we also need to adjust our weights and biases to minimise the error and "backpropagate" from output layer -> hidden layer -> input layer and update the weights and biases based on the minimised function / partial derivatives we calculated.*

How does it calculate error what do you mean? Why does this work?
What is learning? Which weights and bias minimise a certain cost function?

Focus on one example:
Input 2, lets say this is our activations based on random assignments of weights and biases.

**Activations**

<pre>
0 : 0.5
1 : 0.8
2 : 0.2
3 : 1.0 (white)
4 : 0.4
5 : 0.6
6 : 1.0 (white)
7 : 0.0 (black)
8 : 0.2
9 : 0.1
</pre>

This is utter trash like we talked about.
We want it to be like:

**Activations**
<pre>
0 : 0.0
1 : 0.0
2 : 1.0 (white)
3 : 0.0
4 : 0.0
5 : 0.0
6 : 0.0
7 : 0.0
8 : 0.0
9 : 0.0
</pre>
We want that third value to get nudged up while all others get nudged down. 

The sizes of these nudges should be proportional to how far away each current value is from target value.

What I mean by this:

- Increase in number 2 activation is more important than decrease in number 8 neuron (which is already 0.2 close to 0)

- So let's take neuron2

neuron2 = $ \sigma(\sum_n w_n a_n + b) $

What can we change:

- Increase bias.
- Incerase weights.
- Change activations from previous layer.

It makes sense to increase weights in proportion to activation function of the neuron. 

If neuron already has high activation function (high probability of being that number), you want to increase weight of that neuron (more importance to that neuron)

We need to increase weights of neurons that contribute to neuron 2 in a more powerful way. That makes sense.

Similarily we change the activation function of previous layers in proportion to weights.

Biggest increases in weights — the biggest strengthening of connections—happens between neurons that are the most active and the ones which we wish to become more active.

In practice it's really time consuming for the computer to calculate all gradients and upgrade weights for ALL training data. Hence we use schoastic(randomized) gradient descent where we:

- Shuffle Training Data.
- Randomly subdivide into mini batches.
- Go through all mini batches and make these adjustments until you converge for your local loss function.

The bias associated with the digit-2 neuron should be increased, because that will cause the activation of the digit-2 neuron to increase. All the other output activations should be decreased, which requires decreasing their associated biases.


Code for the **Backward Pass**:

```python
error = predictions - labels # This is (y' - y) for each sample
sigmoid_derivative = predictions * (1 - predictions) # This is sigma'(z) for each sample
delta = error * sigmoid_derivative # This is (y' - y) * sigma'(z) for each sample

# Calculate the partial derivatives (gradients) of the Cost with respect to weights and bias
# partial_derivative_error_wrt_weights corresponds to dC/dW
# partial_derivative_error_wrt_bias corresponds to dC/db
partial_derivative_error_wrt_weights = (2 / len(labels)) * np.dot(features.T, delta)  # using chain rule
partial_derivative_error_wrt_bias = (2 / len(labels)) * np.mean(delta) # using chain rule

# update weights and bias using the calculated gradients (Gradient Descent step)
weights -= learning_rate * partial_derivative_error_wrt_weights
bias -=  learning_rate * partial_derivative_error_wrt_bias
gradients = [] # assume this is a matrix which just stores all results of dC/dw and dC/db
gradients.append(weights, bias) # This line looks a bit off in the original, `gradients` should likely be a list of gradient vectors, not the updated weights/bias themselves.
```

**Backward because as the gradients are computed by propagating sensitivity backward from the output layer to the input layer.**


Once these gradients are found,
*We're going to tweak these parameters based on the loss function gradient.*

Slightly tweak the knobs oppositve to the gradient.

After each adjustment we need to redo forward and backward passes since the loss functions have changed.

Performing this loop of:

- Forward Pass
- Backward Pass
- Nudge knobs
- Repeat 1-3

**is the essence of training modern machine system.**

As long as your fancy model can be decomposed as a sequence of differentiable functions, you can apply backprop to optimise the parameters.


### Why is it fast?

In what sense is backpropagation a fast algorithm? To answer this question, let's consider another approach to computing the gradient. 

Imagine it's the early days of neural networks research. Maybe it's the 1950s or 1960s, and you're the first person in the world to think of using gradient descent to learn! But to make the idea work you need a way of computing the gradient of the cost function. 

You think back to your knowledge of calculus, and decide to see if you can use the chain rule to compute the gradient. But after playing around a bit, the algebra looks complicated, and you get discouraged. 

So you try to find another approach. You decide to regard the cost as a function of the weights C=C(w) alone (we'll get back to the biases in a moment). You number the weights w1,w2,…, and want to compute ∂C/∂wj for some particular weight wj. An obvious way of doing that is to use the approximation where ϵ>0 is a small positive number, and ej is the unit vector in the jth direction. In other words, we can estimate ∂C/∂wj by computing the cost C for two slightly different values of wj.

Backpropagation is simply a dynamic‐programming implementation of this sum‐of‐products **in linear time** $O(N)$, rather than $O(N^2)$ or worse.

---

- **Finite‐difference**: $O(N)$ forward passes for $N$ weights → **slow**.  
- **Backpropagation**: 1 forward pass + 1 backward pass → **fast**.  
- Uses the **chain rule** to share and reuse intermediate derivatives,  
  computing the entire gradient vector $\\\nabla C$ efficiently.

*Backpropagation algorithm as providing a way of computing the sum over the rate factor for all these paths. Or, to put it slightly differently, the backpropagation algorithm is a clever way of keeping track of small perturbations to the weights (and biases) as they propagate through the network, reach the output, and then affect the cost.*


---

## Part 6: Problems with Gradient Descent

## Vanishing Gradient Problem

So what happens when you backprop? You are essentially using an activation function (sigmoid/tanh) to squash numbers between 0 to 1 and then using chain rule multiply them to achieve backpropagation. 

If you have multiple (ALOT) of layers & you're doing this → The value at which the initail weights learn (by the time it gets there) becomes close to 0 so they don't end up learning.

If you're using sigmoid activations in a deep network, and many of your neurons' inputs fall into the "saturated" regions, their derivatives will be close to zero (e.g., 0.1, 0.01, or even smaller).

When you multiply many such small numbers together during backpropagation  
(e.g., $0.25 \times 0.25 \times 0.25 \dots$),  the result becomes an extremely small number very quickly.

This "vanishing" gradient means that the weights in the early layers receive an almost zero gradient signal and the network never really learns anything.

### Dead Neuron Problem

Negative Input: If the weighted sum of inputs to a ReLU neuron (before applying the activation function) is negative, the ReLU function will output 0 (defination of $RelU : f(a) = max(0, a)$)

*Zero Gradient:*
When the output is 0, the derivative of the ReLU function with respect to its input is also 0. 

During backpropagation, the gradient of the loss with respect to the neuron's weights and biases is calculated by multiplying the upstream gradient with the local gradient. 

If the local gradient is 0, then the gradients for the weights and biases connected to this neuron become 0.

*No Weight Updates:*
If the gradients are 0, the weights and biases of that neuron will not be updated during subsequent training iterations.

Permanent Inactivity: This means the neuron is effectively "dead." It will always output 0, regardless of the input, and it will never learn or contribute to the network's learning process. It's stuck in an inactive state.

Solution to this? Use Leaky ReLU function which never gets 0.

$$ f(x) =
\begin{cases} 
x & \text{if } x > 0 \\
\alpha x & \text{if } x \leq 0 
\end{cases}
$$
Where:

- $x$: Input to the activation function.  
- $\alpha$: A small positive constant e.g., $(0.01$) that determines the slope for negative input values.


## Vanishing and exploding gradients problem with proof and how to tackle them:

- When training deep neural networks, gradients can sometimes become very small (vanish) or very large (explode) as they are propagated backward through the layers. This can lead to slow convergence or unstable training.

- Consider a deep network with L layers, where each layer applies a linear transformation followed by an activation function. For simplicity, let's assume we have a network with only linear layers (no activation functions) and identical weight matrices W for each layer.

- The output of the network can be expressed as: Y = W^L * X

- During backpropagation, the gradient of the loss L with respect to the input X can be dL/dX = (W^T)^L * dL/dY

- If the largest singular value of W is greater than 1, the gradients will explode exponentially with the number of layers L. Conversely, if the largest singular value of W is less than 1, the gradients will vanish exponentially.

- To mitigate vanishing and exploding gradients, several techniques can be employed:

1. Weight Initialization: Use techniques like Xavier or He initialization to set the initial weights in a way that maintains the variance of activations and gradients across layers.
2. Activation Functions: Use activation functions like ReLU that do not saturate for positive inputs, helping to maintain gradient flow.
3. Batch Normalization: Normalize the inputs to each layer, which helps stabilize the learning process and maintain gradient magnitudes.
4. Gradient Clipping: Limit the magnitude of gradients during backpropagation to prevent exploding gradients.
5. Residual Connections: Use architectures like ResNets that allow gradients to flow directly through skip connections, alleviating vanishing gradients.

> Gradients in deep networks are repeatedly multiplied during backpropagation; if this multiplication grows (>1) gradients explode, if it shrinks (<1) gradients vanish.

---

## Solutions to make training stable 

#### Batch Normalization

Normalizes pre-activations:
$$ \hat{z} = \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} $$

**Effect:**

- Stabilizes activation scale
- Keeps Jacobian singular values near 1
- Improves gradient flow

---

### Residual Connections (ResNets)

Forward:
$$ x_{l+1} = x_l + F(x_l) $$

Backward:
$$ \frac{\partial \mathcal{L}}{\partial x_l}
=
\frac{\partial \mathcal{L}}{\partial x_{l+1}}
\left(I + \frac{\partial F}{\partial x_l}\right) $$

Identity path ensures gradients never fully vanish.

---

Dropout and why it's necessary:

What do we expect from a good model?

1. Good fit to training data (low training error)
2. Good generalization to unseen data (low test error)

Classical generalization theory suggests that to close the gap between train and test performance, we should aim for a simple model.
Simplicity can come in the form of a small number of dimensions
 Another useful notion of simplicity is smoothness, i.e., that the function should not be sensitive to small changes to its inputs. For instance, when we classify images, we would expect that adding some random noise to the pixels should be mostly harmless

Method is called dropout because we literally drop out some neurons during training. Throughout training, on each iteration, standard dropout consists of zeroing out some fraction of the nodes in each layer before calculating the subsequent layer.

- Recall the MLP with a hidden layer and five hidden units:
- When we apply dropout to a hidden layer, zeroing out each hidden unit with probability, the result can be viewed as a network containing only a subset of the original neuronsA (h2 and h5 are removed)
 Consequently, the calculation of the outputs no longer depends on h2 or h5 and their respective gradient also vanishes when performing backprop.

![dropout](pictures/dropout.png)

Typically, we disable dropout at test time. Given a trained model and a new example, we do not drop out any nodes and thus do not need to normalize


```python
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return torch.zeros_like(X)
    mask = (torch.rand(X.shape) > dropout).float()
    return mask * X / (1.0 - dropout)

def main():
    # pass our input X through the dropout operation, with probabilities 0, 0.5, and 1, respectively.
    X = torch.arange(16, dtype = torch.float32).reshape((2, 8))
    print('dropout_p = 0:', dropout_layer(X, 0))
    print('dropout_p = 0.5:', dropout_layer(X, 0.5))
    print('dropout_p = 1:', dropout_layer(X, 1))

```

```text
dropout_p = 0: tensor([[ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.],
        [ 8.,  9., 10., 11., 12., 13., 14., 15.]])
dropout_p = 0.5: tensor([[ 0.,  2.,  0.,  6.,  8.,  0.,  0.,  0.],
        [16., 18., 20., 22., 24., 26., 28., 30.]])
dropout_p = 1: tensor([[0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 0., 0., 0., 0.]])
```

```python

# During practice
# The model below applies dropout to the output of each hidden layer (following the activation function). We can set dropout probabilities for each layer separately. A common choice is to set a lower dropout probability closer to the input layer. We ensure that dropout is only active during training.

class DropoutScratch(d2l.Classifier):
    def __init__(self, number_outputs, num_hidden_1, num_hidden_2, dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        self.fc1 = nn.Linear(self.number_inputs, num_hidden_1)
        self.fc2 = nn.Linear(num_hidden_1, num_hidden_2)
        self.fc3 = nn.Linear(num_hidden_2, number_outputs)
        self.relu = nn.ReLU()

    def forward(self, X):
        H1 = self.relu(self.fc1(X.reshape(-1, self.number_inputs)))
        if self.training:
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = self.relu(self.fc2(H1))
        if self.training:
            H2 = dropout_layer(H2, self.dropout_2)  
        return self.fc3(H2)

hparams = {'num_outputs':10, 'num_hiddens_1':256, 'num_hiddens_2':256,
           'dropout_1':0.5, 'dropout_2':0.5, 'lr':0.1}
model = DropoutScratch(**hparams)
data = d2l.FashionMNIST(batch_size=256)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)

# With high-level APIs, all we need to do is add a Dropout layer after each fully connected layer, passing in the dropout probability as the only argument to its constructor. During training, the Dropout layer will randomly drop out outputs of the previous layer (or equivalently, the inputs to the subsequent layer) according to the specified dropout probability. When not in training mode, the Dropout layer simply passes the data through during testing.
```

---

# Part 7: Full Implementation (Scratch & Libraries)

We have gathered enough theory to build our own program that correctly identifies number from handwritten images. This is the hello world of neural networks.

## About the dataset

The MNIST data comes in two parts. The first part contains 60,000 images to be used as training data. These images are scanned handwriting samples from 250 people, half of whom were US Census Bureau employees, and half of whom were high school students. 

All images are like this:

![MNIST](https://i.ibb.co/n8jq9KQd/Screenshot-2025-06-12-at-10-02-06-AM.png)

The images are greyscale and 28 by 28 pixels in size. The second part of the MNIST data set is 10,000 images to be used as test data. 

We'll use the test data to evaluate how well our neural network has learned to recognize digits. To make this a good test of performance, the test data was taken from a different set of 250 people than the original training data. This helps give us confidence that our system can recognize digits from people whose writing it didn't see during training.

What we want it to predict *(Ideal Output)*

![Output](https://i.ibb.co/RkmDmCky/mnist-Hotcoded.png)

### MNIST from Scratch (Using Numpy)

```python
import numpy as np
"""
if we want to create a Network object with 2 neurons in the first layer, 3 neurons in the second layer, and 1 neuron in the final layer:
    net = Network([2, 3, 1])

net.weights[1] is a Numpy matrix storing the weights connecting the second and third layers of neurons (Python counts from 0)
"""
class Network:
    def __init__(self, sizes) -> None:
        ''' This creates a network with layers and indicates how many neurons in each layer (sizes)'''
        self.num_layers = len(sizes)
        self.sizes = sizes
        # randomly initialise the weights and bias
        self.bias = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])]

    def sigmoid(self, z) -> float:
        ''' Activation function to convert probability in range 0 -> 1 '''
        return 1.0 / (1.0 + np.exp(-z))
        # relu : return max(0, z) 

    def sigmoid_derivative(self, z) -> float:
        ''' Derivative of sigmoid : we need this for calculating partial derivative of cost function '''
        return self.sigmoid(z) * (1 - self.sigmoid(z)) 

    def forward(self, activation) -> float:
        ''' Return output of neural network '''
        for b, w in zip(self.bias, self.weights):
            activation = self.sigmoid(np.dot(w, activation) + b) # sigmoid(wx + b) (wx = dot product if you think about how matrix works)
        return activation

    def SGD(self, training_data, epochs, mini_batch_size, learning_rate, test_data=None):
        """
        Train the neural network using mini-batch stochastic gradient descent.  
        The "training_data" is a list of tuples "(x, y)" representing the training inputs and the desired outputs.
        If "test_data" is provided then the network will be evaluated against the test data after each epoch, and partial progress printed out.
        epochs is just a fancy name for number of iterations.
        """
        if test_data:
            n_test = len(test_data)
        n = len(training_data) # otherwise
        for epoch in range(epochs):
            np.random.shuffle(training_data)
            mini_batches = [training_data[k : k + mini_batch_size] for k in range(0, n, mini_batch_size)]
            # for each mini_batch we apply a single step of gradient descent
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, learning_rate)
            
            if test_data:
                accuracy = self.evaluate(test_data)
                accuracy_percentage = (accuracy / n_test) * 100
                print( f"Epoch {epoch}: {accuracy} / {n_test}") 
            else:
                print(f"Epoch {epoch} complete") 

        print(f"Accuracy : {accuracy_percentage:.2f}%")
            
    def update_mini_batch(self, mini_batch, learning_rate):
        ''' Update weights and biases by applying Gradient Descent to single mini batch (list of tuples (x,y) representing training inputs and their desired outputs for this mini batch) '''
        # initialise gradients to 0
        # the sum of the gradients of the loss function with respect to the biases for all examples in the mini-batch.
        sum_of_bias_gradients = [np.zeros_like(b) for b in self.bias]
        sum_of_weight_gradients = [np.zeros_like(w) for w in self.weights]
        # Calculate gradient for each example in mini batch.
        for x, y in mini_batch:
            grad_b, grad_w = self.backprop(x, y)
            # update sum of bias and weight gradients (elementwise addition for gradients)
            # the overall gradient used to update the weights and biases is the average of the gradients computed for each individual training example within that mini-batch.
            sum_of_bias_gradients = [bias_sum + gradient_bias for bias_sum, gradient_bias in zip(sum_of_bias_gradients, grad_b)]
            sum_of_weight_gradients = [weight_sum + gradient_weight for weight_sum, gradient_weight in zip(sum_of_weight_gradients, grad_w)]
        
        mini_batch_size = len(mini_batch)
        learning_rate_scaled = learning_rate / mini_batch_size
        # update weights and biases using avg gradients
        self.weights = [
            w - learning_rate_scaled * weight_sum
            for w, weight_sum in zip(self.weights, sum_of_weight_gradients)
        ]

        self.biases = [
            b - learning_rate_scaled * bias_sum
            for b, bias_sum in zip(self.bias, sum_of_bias_gradients)
        ]

    def backprop(self, x, y):
        """
        Calculates the gradient for the cost function C_x
        for a single training example (x, y) using backpropagation.

        Args:
            x (np.ndarray): The input feature vector.
            y (np.ndarray): The true label/target output vector.

        Returns:
            tuple[list[np.ndarray], list[np.ndarray]]: A tuple containing
            (grad_b, grad_w), which are layer-by-layer lists of numpy
            arrays representing the gradients for biases and weights, 
            respectively.
        """
        grad_b, grad_w = [np.zeros_like(b.shape) for b in self.bias], [np.zeros(w.shape) for w in self.weights]
        # forward pass
        # input layer activation and list to store all activations (layer by layer)
        activation = x
        activations = [x]
        all_z = [] # list to store all zs = (wx + b) and activation is basically sigmoid(z) 
        for b, w in zip(self.bias, self.weights):
            z = np.dot(w, activation) + b
            all_z.append(z)
            activation = self.sigmoid(z)
            activations.append(activation)

        # backward pass
        # activations[-1] is the output layer's activation (by output layer I mean last layer)
        # all_z[-1] is the weighted input for the output layer
        error = self.cost_derivative(activations[-1], y) * self.sigmoid_derivative(all_z[-1])
        # update last layers
        grad_b[-1] = error
        grad_w[-1] = np.dot(error, activations[-2].T) # a^(L-2) * error = partial derivative of cost wrt weight of last layer

        # Iterate backward through the layers (from second-to-last to input)
        # We iterate in reverse order of layers (from output towards input).
        # Layer 1 is the first hidden layer (weights[0], biases[0]).
        # Layer L-1 is the last hidden layer (weights[-2], biases[-2]).
        for layer_idx in reversed(range(self.num_layers - 1)):
            # skip last layer (we handled that above)
            if layer_idx == self.num_layers - 2: 
                continue 
            z = all_z[layer_idx]
            sd = self.sigmoid_derivative(z)
            # Error propagation: delta for current layer from delta of next layer
            error = np.dot(self.weights[layer_idx + 1].T, error) * sd

            # Gradients for current layer's biases and weights
            grad_b[layer_idx] = error
            grad_w[layer_idx] = np.dot(error, activations[layer_idx].T)

        return grad_b, grad_w

    
    def cost_derivative(self, output_activations, y):
        ''' Return prediction - actual '''
        return output_activations - y


    def evaluate(self, test_data):
        ''' Return the number of test inputs for which the network outputs correct result '''
        test_results = [
                        (np.argmax(self.forward(x)), y) for (x, y) in test_data
                        ]
        return sum(int(x == y) for (x, y) in test_results)

training_data, validation_data, testing_data = mnist_loader.load_data_wrapper()

# 784 input image pixels, 30 hidden neurons, 10 output neurons consisting of probability of images
net = network.Network([784, 30, 10])

# use stochastic gradient descent to learn from the MNIST training_data over 30 epochs, with a mini-batch size of 10, and a learning rate of η = 0.01
net.SGD(training_data, 30, 10, 0.01, test_data=testing_data)

# Predicting new image
def preprocess_image(image_path):
    """
    Loads an image, converts to grayscale, resizes to 28x28,
    normalizes pixels, and reshapes to (784, 1) numpy array.
    """
    try:
        img = Image.open(image_path).convert('L') # grayscale
        img = img.resize((28, 28)) 
        img_array = np.array(img) 

        # MNIST pixels are 0 (black) to 255 (white).
        # Flatten and transpose to (784, 1) column vector
        img_vector = np.reshape(img_array, (784, 1)) / 255.0
        return img_vector

    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return None
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

image_path = Path(__file__).parent / "data" / "sample_digit.jpg"
processed_image = preprocess_image(image_path)
if processed_image is not None:
    output_activation = net.forward(processed_image)
    prediction = np.argmax(output_activation) # idx of neuron with highest activation
    print("\nNetwork Output Activations (confidence for each digit 0-9):")
    for i, val in enumerate(output_activation.flatten()):
            print(f"  Digit {i}: {val * 100:.2f}%")
    print(f"\nPredicted digit: {prediction}")
else:
    print("Could not make a prediction due to image processing error.")


```
Let's try it for this sample image:

![9](https://i.ibb.co/mMQXZbS/Screenshot-2025-06-12-at-12-36-17-AM.png)

**Output**
```text
Epoch 0: 2718 / 10000
Epoch 1: 3465 / 10000
Epoch 2: 3928 / 10000
Epoch 3: 4300 / 10000
Epoch 4: 4650 / 10000
Epoch 5: 5049 / 10000
Epoch 6: 5531 / 10000
Epoch 7: 5907 / 10000
Epoch 8: 6255 / 10000
Epoch 9: 6504 / 10000
Epoch 10: 6704 / 10000
Epoch 11: 6888 / 10000
Epoch 12: 7043 / 10000
Epoch 13: 7165 / 10000
Epoch 14: 7266 / 10000
Epoch 15: 7358 / 10000
Epoch 16: 7441 / 10000
Epoch 17: 7508 / 10000
Epoch 18: 7583 / 10000
Epoch 19: 7661 / 10000
Epoch 20: 7722 / 10000
Epoch 21: 7793 / 10000
Epoch 22: 7830 / 10000
Epoch 23: 7878 / 10000
Epoch 24: 7914 / 10000
Epoch 25: 7957 / 10000
Epoch 26: 7991 / 10000
Epoch 27: 8052 / 10000
Epoch 28: 8073 / 10000
Epoch 29: 8119 / 10000
Accuracy : 81.19% (It means it predicted 8119 images correctly out of 10000)

Network Output Activations (probability for each digit 0-9):
  Digit 0: 0.21%
  Digit 1: 0.08%
  Digit 2: 0.06%
  Digit 3: 0.53%
  Digit 4: 17.36%
  Digit 5: 2.49%
  Digit 6: 2.85%
  Digit 7: 0.12%
  Digit 8: 48.34%
  Digit 9: 70.89% # highest

Predicted digit: 9 # correct
```

This was tedious, hence we have libraries like PyTorch/TensorFlow that already does this calculus for us.


### Basic Model in Libraries like Pytorch/

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Define a transform to normalize the data
transform = transforms.Compose([
    transforms.ToTensor(), # Converts image to tensor and scales to [0, 1]
    transforms.Normalize((0.1307,), (0.3081,)) # Standardize with MNIST's mean and std
])

# Download and load the training, testing data
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Load data
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=1000, shuffle=False)

class PyTorchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp_to_hidden = nn.Linear(3, 3) # inp to hidden layer
        self.relu = nn.ReLU() # activation function
        self.hidden_to_pred = nn.Linear(3, 3) # hidden to output layer

    # Takes input
    def forward(self, x):
        x = self.inp_to_hidden(x)
        x = self.relu(x)
        x = self.hidden_to_pred(x)
        return x 

model = PyTorchNet()
loss = nn.CrossEntropyLoss() # target - pred 

optimizer = optim.Adam(model.parameters(), lr=0.01) # weights = (weights - learning_rate) * derivative

epochs = 2000
for epoch in range(epochs):
    for xb, yb in loader:
        optimizer.zero_grad() # reset weights to 0 after each batch so that they are updated correctly
        pred = model(xb) # calculate prediction
        final_loss = loss(pred, yb) # loss of prediction
        final_loss.backward() # apply backpropagation to this 
        optimizer.step() # update weights correctly
    if epoch % 500 == 0: # every 500th iteration : print loss
        print(f"Epoch {epoch}, Loss : {final_loss.item():.4f}")

# prediction
with torch.no_grad():
    pred = model(features)
    probs = torch.softmax(pred, dim=1)
    prediction = torch.argmax(probs, dim=1) # take the highest probability (example : correct digit in our MNIST example)
    print("\nPredicted class probabilities:\n", probs) # probability of each class (example : 0 - 9 all digit probabilities)
    print("Predicted classes:", prediction) # predicted outputs
    print("True classes:", targets) # actual outputs
```

**Output**

![Output](https://i.ibb.co/zT52v6kZ/outp-ut.png)

## Loss vs Accuracy graph:

![AccuracyLoss](https://i.ibb.co/7JYwZ4hV/accyracy.png)

**Makes sense, loss goes down and accuracy of the model goes up over time.**

## Conclusion

In a much larger sense these parameter / weights are just probabilities of all english words that are given to an LLM like chatGPT.

LLMs have hundreds of these parameters. They begin at random and repeatedly refined based on text (chatgpt uses wikipedia text) → Backpropagation is used to tweak all paramters so that it makes the model a little more likely to choose the true last word (accurate word) instead of other words.

*Example:*
I am going to the bank to deposit some _

Probabilties : money, cash, blood, ashes, etc... (Actual last word here is money)

Classifying Images or Generating Texts (GPT) uses these ideas at the core.

Neural networks are the base for understanding AI. Transformers, Attention and all cutting edge AI papers are based on this simple key idea of y = mx + c and how to find the slope and intercept of this line in order to minimise our loss.
