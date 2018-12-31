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
Sample [ 1.0668802   0.19454929 -0.53082895  0.09190083 -0.17753708 -0.91930884 -2.0777557   2.0391903   0.8028997  -0.9309037 ]
```