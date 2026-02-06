# Microdiff (Autodiff + Tensor, TypeScript)

Educational “from scratch” project that explores how neural networks work under the hood:

- **`src/autodiff/`** - a scalar-based automatic differentiation engine (micrograd-style) with a tiny MLP.
  - Includes examples:
    - **`main.ts`**: simple linear regression using scalar autodiff
    - **`main-mlp.ts`**: trains an MLP to learn **XOR**
- **`src/tensor/`** - an **in-progress** Tensor core (Float32Array-backed) with indexing/strides utilities and the foundation for tensor autograd.

## Why this repo exists

The goal is learning and experimentation:
- build a minimal computation graph
- implement backprop by topological traversal
- train a tiny neural net end-to-end
- then scale the ideas to tensors (shapes/strides/broadcasting)

## Project structure

```
src/
  autodiff/
    class/        # Value, Neuron, Layer, MLP
    main.ts       # linear regression demo
    main-mlp.ts   # XOR training demo
  tensor/
    classes/      # Tensor (WIP)
    utils/        # indexing, strides, broadcasting helpers, factories
```

## Getting started

### Requirements
- Node.js (LTS recommended)
- pnpm (or npm/yarn)

### Install & build
```bash
pnpm install
pnpm run build
```

### Run demos
```bash
# scalar autodiff: linear regression
pnpm run script

# scalar autodiff: MLP learns XOR
pnpm run script-mlp
```

## Notes on the Tensor folder (WIP)

The tensor side currently contains:
- `Tensor` class: shape/strides/offset, graph links (`parents`), `backward()` topo traversal
- utilities for indexing and stride computation
- factories like `zeros`, `ones`, `tensor`, `transpose`, `broadcastShapes`, reductions (WIP/iterating)

Planned next steps:
- elementwise ops (+ broadcasting) with gradients
- matmul + reductions
- softmax / cross-entropy as a single node
- small training loop using tensors

## License

MIT (or choose another license if you prefer).
