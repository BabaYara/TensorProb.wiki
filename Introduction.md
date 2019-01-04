## An Introduction to Probabilistic Modelling using Tensorflow Probability

The basic unit of a probabilistic program is the *stochastic function*. A **stochastic function** is an arbitrary python callable composed of: 
- A deterministic python code
- A set of primitive stochastic functions that call random number generators.

A stochastic function as we will refer to it going forward is a Python object with sample and probability methods. Mathematical stochastic variables are defined on some event space and map these events to the real line. Our python equivalent stochastic variable is defined over some subset of the Borel reals and so we can sample from it. The `sample` method returns real numbers which represent events in the event space. The `probability` method takes real numbers that represent events in the event space and returns a number that tells us how probable the inputs are. 

Our interest in python stochastic functions is to used them in creating Bayesian models. A model refers to a simplified representation of reality or an abstract description of some data generating process. Our primary aim in this first tutorial is to build such a model using simple stochastic functions. We will later see how expressing models as stochastic functions will allow us to 
- compose, 
- reuse
- import 
- serialize 
our ideas like regular python callables.  

```python
from tensorflow_probability import edward2 as ed
import tensorflow_probability as tfp
import tensorflow as tf 
tfe = tf.contrib.eager
tf.enable_eager_execution()

tf.set_random_seed(0)
```

## Primitive Stochastic Functions
Primitive stochastic functions are an important class of stochastic functions that come baked into tensorflow probability. As of tensorflow_probability 0.5, these primitive functions are housed inside the `tfp.distributions` subclass. From this primitive class, you can create your own custom probability distribution using *tfp.bijectors*. Bijectors are reversible and composable transformations of random variables allowing us to define a new distribution as some deterministic transformation of a more primitive distribution/stochastic function.  

Using primitive stochastic functions is easy. For example, let us create a standard normal random variable:
```python
tfd = tfp.distributions 

loc   = 0.0                                         # mean 
scale = 1.0                                         # standard deviation

std_normal = tfd.Normal(loc = loc, scale = scale)   # Normal(0, 1)
std_normal

## <tfp.distributions.Normal 'Normal/' batch_shape=() event_shape=() dtype=float32>
```

Just like a mathematical random variable, we can sample from this random variable:


```python
std_normal.sample([1])                 # Draw a single sample from the standard normal distribution object

## <tf.Tensor: id=23, shape=(1,), dtype=float32, numpy=array([1.5110626], dtype=float32)>
```

Say we observe some random variable produce the number `1.0`. We may interested in asking the question, "what is the probability this number was produced by our random function (the *standard normal variable*)? To answer this question:

 ```python
std_normal.prob([1.0])                 # P[x = 1.0] = ?

## <tf.Tensor: id=180, shape=(1,), dtype=float32, numpy=array([0.24197072], dtype=float32)>
```
Similarly, we can ask, "What is the probability of observing 1.0 or number less than that given we are sampling from a standard normal variable":

 ```python
std_normal.prob([1.0])                 # P[x <= 1.0] = ?

## <tf.Tensor: id=201, shape=(1,), dtype=float32, numpy=array([0.8413447], dtype=float32)>
```

As, tfd.Normal is an instance of a tfp.distribution subclass that takes a location and scale parameter and returns a normally distributed random function.

## A Simple Probabilistic Model

All probabilistic programs are compositional objects. They are built from primitive stochastic functions and deterministic transformations. Since we are ultimately interested in probabilistic programming because we want to model things in the real world, let us begin the journey with a concrete example of a simple model.

Suppose we have a dataset with daily mean temperatures and cloud cover. Before we bring the data to our model, we ant to reason about how temperature can interact with cloud cover. This is to say how might temperature be affected if it is sunny or cloudy. A simple stochastic function that describes this simplified form of reality is given by:

```python
def weather():
    cloudy     = tfd.Bernoulli(name = "cloudy", probs = 0.30).sample(1)    # draw a single sample from a bernoulli dist. with success rate of 30%
    weather    = "cloudy" if cloudy.numpy() == 1.0 else "sunny"            # if sample is success, weather is cloudy, if not, weather is sunny
    
    mean_temp  = {"cloudy": 55.00, "sunny": 75.00}[weather]                
    scale_temp = {"cloudy": 10.00, "sunny": 15.00}[weather]
    
    temp = tfd.Normal(name = "temp", loc = mean_temp, scale = scale_temp)
    return weather, temp.numpy()  
```  

Let us think through the model line by line. 
First, in line 2, we define a binary random variable, "cloudy", which is given by a random draw from the Bernoulli distribution. A Bernoulli distribution is parameterised by a single variable, rate of success, which we set to 30%. In line 3, we define a weather string which is equal to *cloudy* if our random draw from the Bernoulli distribution was a success and equal to *sunny* if it was not. According to our model, it is cloudy 30% of the time and sunny 70% of the time. In line 3, we set the mean temperature to 55 degrees if it is cloudy and to 75 degrees if it is sunny. We define the respective standard deviations in line 5. Finally, we return a stochastic function which can sample from the space of our temperature model and answer simple probabilistic questions conditional on cloud cover; sunny or cloudy. 


```python 
import matplotlib.pyplot as plt
from IPython.core.pylabtools import figsize

_, weather_model = weather()

weather_samples_ = weather_model.sample(1000000).numpy()

plt.figure(figsize(12.5, 4))
plt.title("Sample Distribution of Weather Model")
plt.xlabel("Weather Realizations")
plt.ylabel("Frequencies")
plt.hist(weather_samples_, bins = 1000, histtype = "stepfilled")
plt.savefig("fig01.png")
```  
![Sample Distribution of Weather Model](https://i.imgur.com/BblQR11.png)

[Imgur](https://i.imgur.com/BblQR11.png)

Just like a call to a tfd object, our weather model returns draws (samples) from a *weather distribution*. Repeatedly running the function returns different weather estimates which are relative high if it is sunny and low if it is cloudy. 

**weather** is more than a simple tfd object because it is specified as a joint probability distribution over two named random variables; *cloudy and sunny*. By defining our model as a composition of probability distributions, we can reason about the whole model using the tools of probability theory. For example, we can ask, "if I observe a temperature of 70 degrees, how likely is it to be a cloudy day?"

## Universality: Stochastic Recursion, Higher-Order Stochastic Functions and Random Control Flow

We have seen how to define a simple model. Building on from here to more complex models is easy. For example, 

```python
def ice_cream_sales():
    cloudy, temp   = weather()
    expected_sales = 200.00 if cloudy == "sunny" and temp > 80.00 else 50.00
    ice_cream      = tfd.Normal(name = "ice_cream", loc = expected_sales, scale = 10.00)
    return ice_cream
```

This kind of modularity, familiar to any programmer, is obviously very powerful. But is it powerful enough to encompass all the different kinds of model we would like to express? 

It turns out that because tensorflow probability is embedded in Python, stochastic functions can contain arbitrarily complex deterministic python and randomness can freely affect control flow. For example, we can construct recursive functions that terminate their recursion non-deterministically, provided we take care to pass tfd samples, unique names whenever its called. For example, we can define a geometric distribution that counts the number of failures until the first success like so:

```python
def geometric(p, t = None):
    if t is None:
        t = 0
    sample_ = tfd.Bernoulli(probs = p).sample(name = "x_{}".format(t))

    if sample_.numpy() == 1:
        return 0
    else:
        return 1 + geometric(p, t + 1)

print(geometric(0.5))
```

```
0
```

Note that the names `x_0, x_1, x_2, etc` in geometric() are generated dynamically and that different executions can have different numbers of named random variables. 

We are also free to define stochastic function that accept as input or produce as outputs other stochastic functions:

```python
def normal_product(loc, scale):
    z1 = tfd.Normal(name = "z1", loc = loc, scale = scale).sample(1, name = "z1_")
    z2 = tfd.Normal(name = "z2", loc = loc, scale = scale).sample(1, name = "z2_")
    y  = z1 + z2
    return y

def make_normal_normal():
    mu_latent = tfd.Normal(name = "mu_latent", loc = 0, scale = 1.0).sample(1, name = "mu_latent_")
    fn        = lambda scale: normal_product(mu_latent, scale)
    return fn

print(make_normal_normal()(1.0))
```

```
tf.Tensor([[4.301923]], shape=(1, 1), dtype=float32)
```
Here `make_normal_normal()` is a stochastic function that takes one argument and which, upon execution, generates three named random variables. 

The fact that tensorflow probability supports arbitrary python code like; iteration, recursion, higher order functions, etc; in conjunction with random control flow means that tfp stochastic functions are universal, *i.e* they can be used to represent any computable probability distribution. As we will see in subsequent tutorials, this is incredible powerful. 

It is worth emphasizing that this is one reason why tdp is built on top of tensorflow: dynamic computational graphs are an important ingredient in allowing for universal models that can benefit from GPU-accelerated tensor maths. 

### Next Steps
We have shown how we can use stochastic functions and primitive distributions to represent models in tensorflow probability. In order to learn models from data and reason about them, we need to be able to do inference. This is the subject of the next tutorial. 