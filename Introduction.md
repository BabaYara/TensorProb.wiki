## An Introduction to Probabilistic Modelling using Tensorflow Probability

The basic unit of a probabilistic program is the *stochastic function*. A **stochastic function** is an arbitrary python callable composed of: 
- A deterministic python code
- A set of primitive stochastic functions that call random number generators.

A stochastic function as we will refer to it in this set of tutorials can be any Python object with a ` __call__() ` method, like a function or a method  with the distinguishing function of stochasticity. This means the python object should have the ability to return different values when called with the same arguments. 

A model refers to a simplified representation of reality or an abstract description of some data generating process. Our primary aim in this first tutorial is to build such a model using simple stochastic functions. We will later see how expressing models as stochastic functions will allow us to 
- compose, 
- reuse
- import 
- serialize 
our ideas like regular python callables.  

```python
import tensorflow_probability as tfp
import tensorflow as tf 
tfe = tf.contrib.eager
tf.enable_eager_execution()

tf.set_random_seed(0)

def evaluate(tensors):
    """Evaluates Tensor or EagerTensor to Numpy `ndarray`s.
       Args:
            tensors: Object of `Tensor` or EagerTensor`s; can be `list`, `tuple`, `namedtuple` or combinations thereof.

       Returns:
            ndarrays: Object with same structure as `tensors` except with `Tensor` or `EagerTensor`s replaced by Numpy `ndarray`s.
    """
    if tf.executing_eagerly():
        return tf.contrib.framework.nest.pack_sequence_as(
            tensors,
            [t.numpy() if tf.contrib.framework.is_tensor(t) else t
             for t in tf.contrib.framework.nest.flatten(tensors)])
    return sess.run(tensors)
```

## Primitive Stochastic Functions
Primitive stochastic functions or distributions are an important class of stochastic functions for which we can explicitly compute the probability of an outcome. As of tensorflow_probability 0.5, a large collection of probability distributions and related statistics are housed inside the tfp.distributions subclass. You can also create your own custom probability distribution using *tfp.bijectors*. Bijectors are reversible and composable transformations of random variables allowing us to define a new distribution as some deterministic transformation of a more primitive distribution/stochastic function.  

Using primitive stochastic functions is easy. For example, we can draw 10 samples from the standard normal distribution; N(0,1):
```python
tfd = tfp.distributions 

loc   = 0.0                                         # mean 
scale = 1.0                                         # standard deviation

std_normal = tfd.Normal(loc = loc, scale = scale)   # create a 
standard normal distribution object
```
Here, tfd.Normal is an instance of a tfp.distribution subclass that takes parameters (sufficient statistics) and returns an object with a sample; (sample), prob; (probability) and log_prob; (log probability) methods. 

```python
# A stochastic function is a callable function which we can sample from:
sample  = std_normal.sample(10)  # draw a sample of size 10 from the std normal distribution
sample_ = evaluate(sample)
print("Sample", sample_)
```
```output
Sample [ 1.0668802   0.19454929 -0.53082895  0.09190083 -0.17753708 -0.91930884   -2.0777557   2.0391903   0.8028997  -0.9309037 ]
```

## A Simple Model

All probabilistic programs are built up by composing stochastic functions and deterministic computations. Since we are ultimately interested in probabilistic programming because we want to model things in the real world, let us begin the journey with a concrete example fo a simple model.

Suppose we have a dataset with daily mean temperatures and cloud cover. We want to reason about how temperature interacts with cloud cover conditional on it being sunny or cloudy. A simple stochastic function that describes this simplified form of reality is given by:

```python
def weather():
    cloudy     = tfd.Bernoulli(name = "cloudy", probs = 0.30).sample(1)                             # draw a single sample from a bernoulli dist. with success rate of 30%
    weather    = "cloudy" if cloudy.numpy() == 1.0 else "sunny"            # if sample is success, weather is cloudy, if not, weather is sunny
    
    mean_temp  = {"cloudy": 55.00, "sunny": 75.00}[weather]
    scale_temp = {"cloudy": 10.00, "sunny": 15.00}[weather]
    
    temp = tfd.Normal(name = "temp", loc = mean_temp, scale = scale_temp).sample(1)
    return weather, temp.numpy()  
```  

Let us think through the function line by line. 
First, in line 2, we define a binary random variable, "cloudy", which is given by a random draw from the Bernoulli distribution. A Bernoulli distribution is parameterised by a single variable, rate of success, which we set to 30%. In line 3, we define a weather string which is equal to *cloudy* if our random draw from the Bernoulli distribution was a success and equal to *sunny* if it was not. According to our model, it is cloudy 30% of the time and sunny 70% of the time. In line 3, we set the mean temperature to 55 degrees if it is cloudy and to 75 degrees if it is sunny. We define the respective standard deviations in line 5. Finally, we draw a temperature reading from the *normal distribution* with a mean and standard deviation conditional on cloud cover; sunny or cloudy. 

```python 
sample  = weather()
sample_ = evaluate(sample)
print("Sample from the weather model  :", sample_)
```  

```
Sample from the weather model  : ('sunny', array([47.938072], dtype=float32))
```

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