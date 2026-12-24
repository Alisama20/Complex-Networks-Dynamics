# The method

## Quantities that change continuously

Each node of a `Flow` has one or more variables. The first one, $`x_i`$, goes through the links:

```math
\dot x_i = F\Big(x_i, \dots, \sum_j A_{ij}\, G(x_i, x_j)\Big) .
```

$`A_{ij}`$ is the strength of the link from the node $`j`$ to the node $`i`$. The method `node` of the model is $`F`$, and `link` is $`G`$. For example, in the model of Kuramoto $`G = \sin(x_j - x_i)`$ and $`F = \omega_i + K \sum`$.

The solver is the method of Dormand and Prince of order five [1], from [torchdiffeq](https://github.com/rtqichen/torchdiffeq) [2]. It changes the step to keep the error of each one below `tolerance`. The sum over the links uses the list of links, or the whole matrix if it has more than a quarter of the possible ones, because then it is faster.

## Nodes with two states

Each node of a `Switch` is zero or one. It goes up with the rate $`u_i`$ and down with the rate $`d_i`$, and both depend on $`\sum_j A_{ij} s_j`$, the links from nodes in the state one.

If the neighbours did not change, the probability of the state one after a time $`t`$ would be exactly

```math
p_i(t) = \frac{u_i}{u_i + d_i} + \left( s_i - \frac{u_i}{u_i + d_i} \right) e^{-(u_i + d_i) t} .
```

The program divides the nodes in blocks without links inside. Then all the nodes of a block can change at the same time with this formula, while the others wait. A step goes through the blocks in one order with half of the time, and then in the other order with the rest. This has two properties:

- The error of the probabilities falls with the square of the step. A test compares it with the exact probabilities of a small network.
- If the rates have an equilibrium with detailed balance, such as the ones of `Hopfield`, that equilibrium is exact for any step. If you only need the equilibrium, use `step=1`.

A random network with eight links for each node has about seven blocks, so there is little loss in a graphics card. If everybody has a link to everybody, each node is a block.

## Equilibrium

To find a state with $`\dot x = 0`$ the program makes implicit steps,

```math
x \leftarrow x + \left( \frac{1}{h} - J \right)^{-1} \dot x ,
```

where $`J`$ is the matrix of the derivatives. The step $`h`$ grows when the rates fall [3]. At the beginning this is close to a simulation, and at the end it is the method of Newton. If the result is unstable, or there is no result, it tries again with longer steps.

PyTorch gives the derivatives of $`F`$ and $`G`$ for each node and each link, and the program puts them together:

```math
J_{ij} = \frac{\partial F_i}{\partial x_i}\, \delta_{ij} + \frac{\partial F_i}{\partial \Sigma_i} \left( A_{ij}\, \frac{\partial G}{\partial x_j} + \delta_{ij} \sum_k A_{ik} \frac{\partial G}{\partial x_i} \right) .
```

For this, the result of `node` for a node can only depend on the variables of the same node and on its sum.

The eigenvalues of $`J`$ say what happens to a small disturbance. If all the real parts are negative, it disappears. In `Kuramoto` and `PowerGrid` one eigenvalue is always zero, because nothing changes if all the phases turn together, and `stable` does not count it.

Stable does not mean that a simulation ends there. A power grid with little damping can go back to its equilibrium after a small disturbance, and fall in a blackout after a large one.

## Memory

The network of `memory` has the strengths of Hebb [4],

```math
A_{ij} = \frac{1}{N} \sum_\mu \xi_i^\mu \xi_j^\mu ,
```

where $`\xi = 2s - 1`$ is one or minus one. The rate to fire is $`1 / (1 + e^{-2 h_i / T})`$, with the field $`h_i = \sum_j A_{ij} \xi_j`$. With few patterns the network remembers up to the temperature one.

## References

1. J. R. Dormand and P. J. Prince, *Journal of Computational and Applied Mathematics* **6**, 19 (1980).
2. R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud, *Advances in Neural Information Processing Systems* **31** (2018).
3. C. T. Kelley and D. E. Keyes, *SIAM Journal on Numerical Analysis* **35**, 508 (1998).
4. J. J. Hopfield, *Proceedings of the National Academy of Sciences* **79**, 2554 (1982).
