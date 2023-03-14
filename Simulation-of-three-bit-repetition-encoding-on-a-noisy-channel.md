# Introduction

Consider two agents communicating through a noisy channel. Agent 1 sends a message to Agent 2. Each bit that Agent 1 sends is encoded in a three-bit repetition encoding. A three-bit code will be referred to as a *word*, and a sequence of words will be referred to as a *paragraph*. When transmitting a word, each bit in the word has a probability $p$ of flipping. We wish to assess the expected accuracy of various decoding protocols. In the following, we will discuss the Julia code written to explore this problem, and the results of running that code.

# Analysis

We will estimate the accuracy of decoding protocols via Monte Carlo simulation, and we will compare those results to the analytically calculated results. Let us describe the original bit value sent by Agent 1 by the random variable $Y \sim \mathrm{Bernoulli}(\theta)$. So the prior probability that Agent 1 sends a 1 is equal to $\theta$, and the pdf for $Y$ can be written

```math
f_Y(y) = \theta^y (1-\theta)^{1-y}
```

Now let us define a second random variable, $X$, which is the number of 1's in the word that Agent 2 receives. The distribution of $X$ conditioned on $Y=0$ or $Y=1$ is:

```math
X | Y=0 \sim \mathrm{Binomial}(3, p)
```
```math
X | Y=1 \sim \mathrm{Binomial}(3, 1-p)
```

Thus, the conditional distribution $f_{X|Y}(x|y)$ can be written

```math
f_{X|Y}(x|y) = \binom{3}{x} \left( p^{3-x} (1-p)^x \right)^y \left( p^x (1-p)^{3-x} \right)^{1-y}
```

Now we can use the formula $f_{Y,X}(y, x) = f_{X|Y}(x|y) f_Y(y)$ to write down the joint distribution:

```math
f_{Y,X}(y, x) = \binom{3}{x} \left( \theta p^{3-x} (1-p)^x \right)^y \left( (1-\theta) p^x (1-p)^{3-x} \right)^{1-y}
```

I've written $f_{Y,X}(y, x)$ instead of $f_{X,Y}(x, y)$ because $Y$ can colloquially be said to *generate* or *cause* $X$, so I've chosen to write the arguments in the order of causation.