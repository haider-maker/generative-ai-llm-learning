
# Baseline vs Fine-Tuned Model Evaluation

## Experiment Overview

The original OPT-350M model was compared against its LoRA fine-tuned version.

Both models received identical instructions and used the same generation settings.

- Maximum new tokens: 150
- Sampling: Disabled (`do_sample=False`)
- Padding token: EOS token

## Test 1: Prime Number Function

**Instruction:** Write a Python function that checks whether a given number is prime.

### Baseline OPT-350M

Repeated the prompt and generated irrelevant text about returning a list of prime numbers.

### Fine-Tuned OPT-350M

```python
def prime(n):
    if n == 0:
        return False
    else:
        return True
    return True
```

**Observation:** The fine-tuned model generated a Python function but its logic was incorrect. It did not check divisibility and incorrectly classified several numbers as prime.

## Test 2: List vs Tuple Explanation

**Instruction:** Explain the difference between a Python list and a tuple.

### Baseline OPT-350M

Repeated the instruction and response heading multiple times.

### Fine-Tuned OPT-350M

Generated an explanation claiming that a tuple and a list are collections of items sorted by their order.

**Observation:** The fine-tuned model generated an explanation but the content was factually incorrect.

## Test 3: Factorial Debugging

**Instruction:** Fix a recursive factorial function that was missing a base case.

### Original code

```python
def factorial(n):
    return n * factorial(n - 1)
```

### Baseline OPT-350M

Repeated the original code multiple times.

### Fine-Tuned OPT-350M

Repeated the original code without correcting it.

**Observation:** Neither model successfully solved the debugging task.

## Overall Findings

| Evaluation area | Observation |
|---|---|
| Instruction following | Some improvement after SFT |
| Response formatting | Improvement after SFT |
| Code correctness | Inconsistent |
| Explanation quality | Incorrect in the tested example |
| Debugging | No meaningful improvement observed |

## Conclusion

The initial experiment demonstrated that LoRA-based supervised fine-tuning can change the response behaviour of OPT-350M.

However, improvements in response formatting and instruction following did not consistently translate into correct Python code or reliable explanations.

The evaluation was qualitative and covered only three examples. A larger benchmark with automated Python execution tests is needed before making broader performance claims.

## Future Evaluation

- Build a benchmark of Python programming tasks.
- Evaluate generated code using execution-based test cases.
- Measure instruction-following performance.
- Compare baseline and fine-tuned models quantitatively.
- Explore human preference feedback and reward modelling in a future project phase.
