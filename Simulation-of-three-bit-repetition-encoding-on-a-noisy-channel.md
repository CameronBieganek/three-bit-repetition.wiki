## Introduction

Consider two agents sending messages to each other through a noisy channel. Each bit they send is encoded in a three-bit repetition encoding. A three-bit code will be referred to as a *word*, and a sequence of words will be referred to as a *paragraph*. When transmitting a word, each bit in the word has a probability $p$ of flipping. We wish to assess the expected accuracy of various decoding protocols. In the following, we will discuss the Julia code written to explore this problem, and the results of running that code.

## Foo