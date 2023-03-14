# Introduction

Consider two agents communicating through a noisy channel. Agent 1 sends a message to Agent 2. Each bit that Agent 1 sends is encoded in a three-bit repetition encoding. A three-bit code will be referred to as a *word*, and a sequence of words will be referred to as a *paragraph*. When transmitting a word, each bit in the word has a probability $p$ of flipping. We wish to assess the expected accuracy of various decoding protocols. In the following, we will discuss the Julia code written to explore this problem, and the results of running that code.

# Analysis

We will estimate the accuracy of decoding protocols via Monte Carlo simulation, and we will compare those results to the analytically calculated results. Let us describe the original bit value sent by Agent 1 by the random variable $Y$, which is a Bernoulli random variable with parameter $\theta$. So the prior probability that Agent 1 sends a 1 is equal to $\theta$, and the pdf for $Y$ can be written

```math
a = 1 + b
```