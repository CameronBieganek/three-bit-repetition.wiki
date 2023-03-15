# Introduction

Consider two agents communicating through a noisy channel. Agent 1 sends a message to Agent 2. Each bit that Agent 1 sends is encoded in a three-bit-repetition encoding. A three-bit code will be referred to as a *word*, and a sequence of words will be referred to as a *paragraph*. When transmitting a word, each bit in the word has a probability $p$ of flipping. We wish to assess the expected accuracy of various decoding protocols. In the following, we will tackle the problem both analytically and by simulating the problem with Julia code.


# Accuracy of decoding

Let us describe the original bit value sent by Agent 1 by the random variable $Y$, which follows a Bernoulli distribution with parameter $\theta$:

```math
Y \sim \mathrm{Bernoulli}(\theta)
```

Thus, the prior probability that Agent 1 sends a 1 is equal to $\theta$. Now let us define a second random variable, $X$, which is the number of 1's in the word that Agent 2 receives. The distribution of $X$ conditioned on $Y=0$ or $Y=1$ is,

```math
X | Y=0 \sim \mathrm{Binomial}(3, p)
```
```math
X | Y=1 \sim \mathrm{Binomial}(3, 1-p)
```

We now have enough information to write some Julia code to simulate the random variables $Y$ and $X$. Let's start by loading all the dependencies needed in this report:

```julia
using StatsBase
using Distributions
using StochasticAD
using CairoMakie
```

Now here is the code to sample from $Y$ and $X$:

```julia
# Sampler for the random variable Y.
y(; θ) = rand(Bernoulli(θ))

# Sampler for the random variable X.
function x(y; p)
    effective_ps = [p, 1-p]
    p_effective = effective_ps[y + 1]
    rand(Binomial(3, p_effective))
end

# Sample from the joint distribution of Y and X.
function y_x(; θ, p)
    y_ = y(; θ)
    x_ = x(y_; p)
    y_, x_
end
```

The `effective_ps = [p, 1-p]` line in the sampler for `X` is a trick needed if we plan to use StochasticAD.jl, because StochasticAD.jl does not yet support `if`-`else` statements.

Now let's go back to the math. The pdf for $Y$ can be written

```math
f_Y(y) = \theta^y (1-\theta)^{1-y}
```

The conditional distribution $f_{X|Y}(x|y)$ can be written

```math
f_{X|Y}(x|y) = \binom{3}{x} \left( p^{3-x} (1-p)^x \right)^y \left( p^x (1-p)^{3-x} \right)^{1-y}
```

Now we can use the formula $f_{Y,X}(y, x) = f_{X|Y}(x|y) f_Y(y)$ to write down the joint distribution:

```math
f_{Y,X}(y, x) = \binom{3}{x} \left( \theta p^{3-x} (1-p)^x \right)^y \left( (1-\theta) p^x (1-p)^{3-x} \right)^{1-y}
```

I've written $f_{Y,X}(y, x)$ instead of $f_{X,Y}(x, y)$ because $Y$ can colloquially be said to *generate* or *cause* $X$, so I've chosen to write the arguments in the order of causation.

Now that we understand how to generate samples from our model both analytically and numerically, let's examine decoding protocols that Agent 2 can use and let's assess their accuracy. One possible decoding protocol is *majority rule*: a word is decoded into the bit that occurs most commonly in the word. We will represent this protocol by the random variable $\hat{Y}_\mathrm{maj}$, which is defined as follows,

```math
\hat{Y}_\mathrm{maj} = I \left( X > \frac{3}{2} \right)
```

where $I$ is the indicator function. The random variable `Ŷ_maj` (a bug in Github rendering is forcing me to use inline code instead of LaTeX) is an estimator for the true value, $y$, taken on by the random variable $Y$. Another possible decoding protocol is *minority rule*: a word is decoded into the bit that occurs least commonly in the word. We will represent this protocol by the random variable $\hat{Y}_\mathrm{min}$, which is defined as follows,

```math
\hat{Y}_\mathrm{min} = I \left( X < \frac{3}{2} \right)
```

When $p$ is close to 0, we expect majority rule to be a good protocol, and when $p$ is close to 1, we expect minority rule to be a good protocol. We can derive another protocol by looking at the posterior probability distribution for $Y$, that is, the distribution of $Y$ conditioned on $X$. This distribution can be calculated using Bayes' Theorem:

```math
f_{Y|X}(y|x) = \frac{ f_{X|Y}(x|y) f_Y(y) }{ f_X(x) } 
```
```math
= \frac{ \left( \theta p^{3-x} (1-p)^x \right)^y \left( (1-\theta) p^x (1-p)^{3-x} \right)^{1-y} }{ \theta p^{3-x} (1-p)^x + (1-\theta) p^x (1-p)^{3-x} }
```

If we let $\Gamma$ represent the denominator of the above expression, then we can write

```math
f_{Y|X}(1|x) = \frac{1}{\Gamma} \theta p^{3-x} (1-p)^x
```
```math
f_{Y|X}(0|x) = \frac{1}{\Gamma} (1-\theta) p^x (1-p)^{3-x}
```

It seems reasonable to take as our estimate for $y$ the value of $Y$ that maximizes the posterior probability. In other words, we take the value of $Y$ that is most likely given the value that we have observed for $X$. This estimate for $y$ is called the *maximum a posteriori* (MAP) estimate. Mathematically, this is expressed as follows:

```math
\hat{y}_\mathrm{MAP} = \mathrm{argmax}_y f_{Y|X}(y|x)
```

We can promote $\hat{y}_\mathrm{MAP}$ to a random variable by promoting $x$ to $X$ on the right hand side:

```math
\hat{Y}_\mathrm{MAP} = \mathrm{argmax}_y f_{Y|X}(y|X)
```

The $\hat{Y}_\mathrm{MAP}$ estimator should take on the value 1 when $f_{Y|X}(1|x)$ is greater than $f_{Y|X}(0|x)$, and 0 otherwise. Thus we arrive at the following formula:

```math
\hat{Y}_\mathrm{MAP} = I \left( \theta p^{3-x} (1-p)^x > (1-\theta) p^x (1-p)^{3-x} \right)
```

We can algebraically manipulate the expression inside the indicator function to arrive at the following equivalent system of expressions:

```math
p \in (0, \frac{1}{2}): \ \ \ X > \ln(\frac{1-\theta}{\theta}) / \ln(\frac{1-p}{p}) + \frac{3}{2}
```
```math
p = \frac{1}{2}: \ \ \  \theta > 2
```
```math
p \in (\frac{1}{2}, 1): \ \ \ X < \ln(\frac{1-\theta}{\theta}) / \ln(\frac{1-p}{p}) + \frac{3}{2}
```

So we see that for the MAP estimator, the decision boundary is shifted by an amount that depends on the values of $\theta$ and $p$. If $\theta=1/2$, then the MAP estimator reduces to the majority rule when $p < 1/2$ and the minority rule when $p > 1/2$. If $p=1/2$, then the MAP estimator reduces to guessing based on the prior probability of a 1. In other words, if the prior probability of a 1 ($\theta$) is 0.6, then Agent 2 should decode every word to a 1.

There is a slight inaccuracy in the above system of expressions. If we have $\theta=p=1/2$, then the posterior probability is the same for both $Y=0$ and $Y=1$, so we can in fact guess any value for $Y$ without affecting our accuracy (which will be 0.5).

Now let's code up our three $\hat{Y}$ estimators:

```julia
# Samplers for the estimators (random variables) Ŷ_maj and Ŷ_min.
ŷ_maj(x) = Int(x > 1.5)
ŷ_min(x) = Int(x < 1.5)

# Sampler for the estimator (random variable) Ŷ_MAP.
function ŷ_MAP(x; θ, p)
    msg(param) = "Parameter $param must be in the interval (0, 1)."
    (0 < θ < 1) || throw(ArgumentError(msg("θ")))
    (0 < p < 1) || throw(ArgumentError(msg("p")))

    boundary(θ, p) = 1.5 + log((1-θ)/θ) / log((1-p)/p)

    if p < 0.5
        Int(x > boundary(θ, p))
    elseif p > 0.5
        Int(x < boundary(θ, p))
    else # In this case p == 0.5
        if θ == 0.5
            # In this case, the posterior probability of Y==0 and Y==1 are
            # the same (both equal to 1/2) for all values of x. So there is
            # no unique argmax, so we can pick an arbitrary value for Ŷ.
            1
        else
            Int(θ > 0.5)
        end
    end
end
```

We can run a Monte Carlo simulation with the following code to estimate the accuracy of our $\hat{Y}$ estimators over a range of values of $\theta$ and $p$.

```julia
p_range() = range(start=0.01, stop=0.99, length=99)

function voting_accuracies(Ŷ_sampler; θ, n=50)
    map(p_range()) do p
        mean(1:n) do _
            y, x = y_x(; θ, p)
            ŷ = Ŷ_sampler(x)
            Int(ŷ == y)
        end
    end
end

function MAP_accuracies(; θ, n=50)
    map(p_range()) do p
        mean(1:n) do _
            y, x = y_x(; θ, p)
            ŷ = ŷ_MAP(x; θ, p)
            Int(ŷ == y)
        end
    end
end

function plot_accuracies(path; θ, n)
    majority_rule_accuracies = voting_accuracies(ŷ_maj; θ, n)
    minority_rule_accuracies = voting_accuracies(ŷ_min; θ, n)
    MAP_accuracies_ = MAP_accuracies(; θ, n)

    f = Figure()
    ax = Axis(f, title="Ŷ estimator accuracies, θ=$θ", xlabel="p", ylabel="accuracy")
    f[1, 1] = ax

    ps = p_range()
    lines!(ax, ps, MAP_accuracies_, linewidth=2, label="MAP")
    lines!(ax, ps, majority_rule_accuracies, linewidth=2, label="majority rule")
    lines!(ax, ps, minority_rule_accuracies, linewidth=2, label="minority rule")

    f[1, 2] = Legend(f, ax, framevisible=false)

    save(path, f; px_per_unit=2)
end
```

Here are a few plots of the estimator accuracies for various values of $\theta$ (listed in the title) and $p$ (varied along the horizontal axis). For each setting of the parameters, the estimators are sampled 1000 times. The plotted curves display the average of those samples at each value of $p$.

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/y_hat_estimator_accuracies_theta_0_1.png" width="600">

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/y_hat_estimator_accuracies_theta_0_3.png" width="600">

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/y_hat_estimator_accuracies_theta_0_5.png" width="600">

It is possible to analytically calculate the accuracy of our estimators. First, let us define accuracy random variables for each estimator, as follows:

```math
A_\mathrm{maj} = I(\hat{Y}_\mathrm{maj} = Y)
```
```math
A_\mathrm{min} = I(\hat{Y}_\mathrm{min} = Y)
```
```math
A_\mathrm{MAP} = I(\hat{Y}_\mathrm{MAP} = Y)
```

The expected value of $A_\mathrm{maj}$ can be calculated as follows:

```math
E(A_\mathrm{maj}) = \sum_{y \in R_Y} \sum_{x \in R_X} a_\mathrm{maj}(y, x) f_{Y,X}(y, x) 
```

A similar expression holds for $E(A_\mathrm{min})$ and $E(A_\mathrm{MAP})$. The following Julia functions calculate and plot the analytical accuracies.

```julia
# y before x because y "generates" or "causes" x.
function joint_pdf(y, x; θ, p)
    binomial(3, x)  *
        (θ * p^(3-x) * (1-p)^x)^y  *
            ((1-θ) * p^x * (1-p)^(3-x))^(1-y)
end

y_x_range() = sort(vec(collect(Iterators.product(0:1, 0:3))); by=first)

function analytical_voting_accuracy(Ŷ_sampler; θ, p)
    y_x = y_x_range()

    sum(y_x) do (y, x)
        ŷ = Ŷ_sampler(x)
        accuracy_y_x = Int(ŷ == y)
        accuracy_y_x * joint_pdf(y, x; θ, p)
    end
end

function analytical_MAP_accuracy(; θ, p)
    y_x = y_x_range()

    sum(y_x) do (y, x)
        ŷ = ŷ_MAP(x; θ, p)
        accuracy_y_x = Int(ŷ == y)
        accuracy_y_x * joint_pdf(y, x; θ, p)
    end
end

function analytical_voting_accuracies(Ŷ_sampler; θ)
    map(p -> analytical_voting_accuracy(Ŷ_sampler; θ, p), p_range())
end

function analytical_MAP_accuracies(; θ)
    map(p -> analytical_MAP_accuracy(; θ, p), p_range())
end

function plot_analytical_accuracies(path; θ)
    majority_rule_accuracies = analytical_voting_accuracies(ŷ_maj; θ)
    minority_rule_accuracies = analytical_voting_accuracies(ŷ_min; θ)
    MAP_accuracies = analytical_MAP_accuracies(; θ)

    f = Figure()
    ax = Axis(f, title="Analytical Ŷ estimator accuracies, θ=$θ", xlabel="p", ylabel="accuracy")
    f[1, 1] = ax

    ps = p_range()
    lines!(ax, ps, MAP_accuracies, linewidth=2, label="MAP")
    lines!(ax, ps, majority_rule_accuracies, linewidth=2, label="majority rule")
    lines!(ax, ps, minority_rule_accuracies, linewidth=2, label="minority rule")

    f[1, 2] = Legend(f, ax, framevisible = false)

    save(path, f; px_per_unit=2)
end
```

Here are a few plots of the analytical accuracies:

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/y_hat_analytical_accuracies_theta_0_1.png" width="600">

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/y_hat_analytical_accuracies_theta_0_3.png" width="600">

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/y_hat_analytical_accuracies_theta_0_5.png" width="600">

It turns out that the accuracies of the majority rule estimator and the minority rule estimator are independent of the value of $\theta$. In fact, you can derive the following analytical accuracy of $\hat{Y}\mathrm{maj}$:

```math
E(A_\mathrm{maj}) = (1 - p^3) + 3p(1 - p)^2
```


# Estimating the parameters from data

Now suppose we wish to estimate the values of $\theta$ and $p$ from data. Suppose we have a data set $n$ tuples $(y, x)$. How can we estimate the parameter values? We will describe two approaches here. One classical analytical approach is Maximum Likelihood Estimation (MLE). It is not always possible to calculate an analytical MLE for a given statistical model, but in our case we can. The likelihood in our case can be written as

```math
L(\theta, p) = \prod_{i=1}^n \binom{3}{x_i} \left( \theta p^{3-x_i} (1-p)^{x_i} \right)^{y_i} \left( (1-\theta) p^{x_i} (1-p)^{3-x_i} \right)^{1-y_i}
```

The MLE estimates for $\theta$ and $p$ are the values that maximize the likelihood function. After a bit of math, it can be shown that the estimators are given by

```math
\hat{p} = \frac{1}{3n} \sum_{i=1}^n (x_i - 2 x_i y_i + 3y_i)
```
```math
\hat{\theta} = \frac{1}{n} \sum_{i=1}^n y_i
```

Here is some Julia code to a) generate data from the joint distribution of $Y$ and $X$, and b) calculate the MLE estimates of $\theta$ and $p$:

```julia
# Create an iterator of samples (y, x).
generate_data(; n, θ, p) = (y_x(; θ, p) for _ in 1:n)

function maximum_likelihood_estimator(data)
    θ̂ = mean(first, data)

    p̂ = mean(data) do (y, x)
        (1/3)*x - (2/3)*x*y + y
    end

    θ̂, p̂
end
```

We would also like to take a sampling approach to estimating $\theta$ and $p$ from the data. To do this, we can write a Julia function that samples from a stochastic loss function, and use StochasticAD.jl to take the gradient of the loss function. Then the loss function can be optimized using stochastic gradient descent. We need a loss function that characterizes the difference between the observed data and the data that we sample from $f_{Y,X}(y, x; \theta, p)$. One approach is to calculate the empirical PDF for the observed data and the empirical PDF for the data sampled from $f_{Y,X}(y, x; \theta, p)$, and then sum up the absolute differences between the PDF values. Mathematically, this can be expressed as follows:

```math
\sum_{y \in R_Y} \sum_{x \in R_X} | \hat{f}(y, x) - \hat{f'}(y, x) |
```

where $\hat{f}$ is the empirical PDF for the simulated data and $\hat{f}'$ is the empirical PDF for the observed data. Here is the Julia code for this loss function:

```julia
function make_empirical_pdf(data)
    cm = countmap(data)
    n = length(data)

    function empirical_pdf(y, x)
        # If (y, x) is not in the count map dict, that means
        # that there were zero counts for that value in the
        # data set, hence the default of 0 in `get`.
        count = get(cm, (y, x), 0)
        count/n
    end
end

function make_loss(data; m)
    observed_pdf = make_empirical_pdf(data)

    # Sampler for the loss random variable.
    function loss(ψ)
        θ, p = ψ

        # `data` is the observed data, and `samples` is generated
        # data that we would like to match to the observed data.
        samples = generate_data(; n=m, θ, p)
        sampled_pdf = make_empirical_pdf(samples)

        sum(y_x_range()) do (y, x)
            abs(sampled_pdf(y, x) - observed_pdf(y, x))
        end
    end
end

function plot_loss(data)
    loss = make_loss(data; m=length(data))

    θs = 0.1:0.1:0.5
    ps = p_range()

    mean_loss = map(θs) do θ
        [mean(loss([θ, p]) for _ in 1:1000) for p in ps]
    end

    f = Figure()
    ax = Axis(f, title="Mean Loss", xlabel="p", ylabel="loss")
    f[1, 1] = ax

    foreach(θs, mean_loss) do θ, loss
        lines!(ax, ps, loss, linewidth=2, label="θ=$θ")
    end

    f[1, 2] = Legend(f, ax, framevisible = false)
    f
end
```

And here is a plot of the stochastic loss function averaged over a sample size of 1000, and where the observed data set had 200 samples and was generated with $\theta=0.5$ and $p=0.2$:

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/png/stochastic_loss_curves.png" width="600">

Unfortunately, StochasticAD is not able to differentiate the loss function. It throws an error that says `hash` is not supported. This error is caused by the use of `StatsBase.countmap` in the loss function definition. I tried some other approaches, but they ran into similar issues, since StochasticAD does not support `setindex!` or `if`-`else` blocks. I'm not sure if there's a reasonable way to write this loss function such that StochasticAD can differentiate it.


# Bayesian inference

Bayesian inference is well suited for analyzing our communication problem. Suppose Agent 1 sends a paragraph to Agent 2. The values of $y$ and $x$ are recorded for each word, and this data is used to learn the parameters $\theta$ and $p$. Now suppose that Agent 1 re-sends the same paragraph to Agent 2, and Agent 2 uses the learned values of $\theta$ and $p$ to decode the paragraph. The random variables representing the observed data from the first time the paragraph is sent will be denoted $Y_i$ and $X_i$, where $i \in {1, ..., n}$. The random variables representing the input bits and the output words observed by Agent 2 when the paragraph is transmitted a second time will be denoted $Z_j$ and $W_j$, where $j \in {1, .... n}$. This scenario can be modeled with the following Bayesian model:

```math
\theta \sim \mathrm{Beta}(2, 2)
```
```math
p \sim \mathrm{Beta}(2, 2)
```
```math
Y_i \sim \mathrm{Bern}(\theta)
```
```math
X_i \sim \mathrm{Binom} \left( 3, p^{1-y_i} (1-p)^{y_i} \right) 
```
```math
Z_j \sim \mathrm{Bern}(\theta)
```
```math
W_j \sim \mathrm{Binom} \left( 3, p^{1-z_i} (1-p)^{z_i} \right)
```

This model is represented graphically in the following image:

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/dot/bayes1.png" width="400">

The rectangular boxes around nodes are called *plates* and are a notational device to represent repeated subgraphs. With this model in hand, we can calculate the posterior probability distribution for $Z_j$. In the Bayesian literature, this posterior distribution would typically be denoted $p(\mathbf{z} | \mathbf{y}, \mathbf{x}, \mathbf{w})$. Once we have the posterior distribution, we can use MAP estimation as our decoding protocol to decode the words $w_j$.

A more useful scenario is the scenario where $p$ is measured on one paragraph, and the measured value is used to decode a second paragraph that is different from the first paragraph. In this case, we have two prior probabilities that are probably not equal, $\theta_1 \neq \theta_2$. Luckily, this can easily be handled in the Bayesian framework. Here is a Bayesian model we could use:

```math
\theta_1 \sim \mathrm{Beta}(2, 2)
```
```math
\theta_2 \sim \mathrm{Beta}(2, 2)
```
```math
p \sim \mathrm{Beta}(2, 2)
```
```math
Y_i \sim \mathrm{Bern}(\theta_1)
```
```math
X_i \sim \mathrm{Binom} \left( 3, p^{1-y_i} (1-p)^{y_i} \right) 
```
```math
Z_j \sim \mathrm{Bern}(\theta_2)
```
```math
W_j \sim \mathrm{Binom} \left( 3, p^{1-z_i} (1-p)^{z_i} \right)
```

And here is the graphical representation of that model:

<img src="https://github.com/CameronBieganek/three-bit-repetition/blob/main/dot/bayes2.png" width="400">

Note that now $j$ ranges from 1 to $m$, since the two paragraphs may have different lengths. Once again, we would proceed to calculate $p(\mathbf{z} | \mathbf{y}, \mathbf{x}, \mathbf{w})$ and then use the MAP estimator to decode the words $w_j$.