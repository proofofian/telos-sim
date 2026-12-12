# telos-sim

A toy simulation of capital that looks as if its future is pulling on its past, and a check on where that look comes from.

The model follows the admissibility framework in Ian Staley's work on final-state constraints and on self-optimizing capital. Capital is treated as an optimizing process whose terminal conditions are specified in one of three ways:

| Regime | Who sets the end goal | Who sets the rules that bound it |
| --- | --- | --- |
| `external` | outside the system | outside the system |
| `endogenous` | the system, from its own recent past | outside the system |
| `self_mod` | the system | the system, with occasional interruptions |

Each history tracks the machinic share of capital `a` (the part invested in automated activity) under a ceiling `c` (the largest share the rules allow). The machinic advantage grows with the machinic share, so capital moves toward it by replicator dynamics. The end state is `a >= 0.9` at step 200.

The forward dynamics never look at the end state. A test changes the end state and confirms that every history stays identical.

## Architecture

The `telos` package is plain Python and NumPy. `capital.py` simulates the histories for a regime and then scores them by how they end, `tsvf.py` holds the quantum two-state vector checks, `__main__.py` turns both into the command-line tables, and `plots.py` writes the README figures. The explorer page is a separate JavaScript copy of the same model that runs in the browser and never calls the Python code.

```mermaid
flowchart LR
    U(["python -m telos<br/>summary, teleology, boxes, weak, plot"])
    subgraph pkg["telos package: Python and NumPy"]
        MAIN["__main__.py<br/>argparse commands"]
        subgraph capital["capital.py"]
            PAR["Params<br/>regime, capture, seed, histories"]
            SIM["simulate<br/>replicator dynamics, ceiling, interruptions"]
            HIS[("Histories<br/>a, c, k at every step")]
            TEL["teleology and summary<br/>reached, gap, AUC, readable_at"]
        end
        TSVF["tsvf.py<br/>abl, three_box, weak_value,<br/>pointer, no_signal"]
        PLOTS["plots.py<br/>fan, readability, weak<br/>needs matplotlib"]
    end
    TXT["Tables in the terminal<br/>JSON with teleology --json"]
    PNG["docs/fan.png, readability.png, weak.png"]
    TESTS["tests/test_telos.py<br/>unittest"]
    EXP["explorer/index.html<br/>JavaScript port of the model,<br/>700 histories in the browser"]

    U --> MAIN
    MAIN -- "summary, teleology" --> PAR
    PAR --> SIM --> HIS --> TEL --> TXT
    MAIN -- "boxes, weak" --> TSVF --> TXT
    MAIN -- "plot" --> PLOTS
    PLOTS --> SIM
    PLOTS --> TEL
    PLOTS --> TSVF
    PLOTS --> PNG
    TESTS -.-> capital
    TESTS -.-> TSVF
    EXP -. "reimplements, shares no code" .-> capital
    EXP -. "reimplements" .-> TSVF
```

## Results

All numbers below come from `python -m telos <command>` with the default seed and 4,000 histories.

**1. The end state is admissible only when the rules can move.**

```
regime       reached      share    ceiling   steps to cap
external        0.0%      0.494      0.500             73
endogenous      0.0%      0.495      0.500             22
self_mod       37.7%      0.666      0.670             16
```

Setting its own targets makes capital reach the ceiling more than three times faster (22 steps against 73), but no history gets past it. Only when the ceiling itself is open to revision does any history reach the end state.

**2. Conditioning on the ending makes the past look aimed.**

![fan](docs/fan.png)

Sort the self-modifying histories by how they end and the ones that reach the end state seem to pull away from step 25 on, as if steered. They were not. They were luckier early: 2.48 interruptions in the first 50 steps against 3.25 for the rest. That early luck compounds, because a ceiling that has already risen makes further interruptions rarer (the `capture` parameter: the rules are increasingly written by the system they bound).

**3. Lock-in is what makes the future readable early.**

![readability](docs/readability.png)

With capture on, the share at step 100 alone predicts the ending with an AUC of 0.82. With capture off, the same prediction stays near chance much longer and only passes 0.8 at step 145. The apparent teleology is strongest exactly where the dynamics lock in. That is a forward-causal explanation of a backward-looking appearance.

**4. A quantum future boundary is just as silent.**

The `tsvf` module runs the two-state vector formalism on a qubit.

```
     eps   weak value    pointer / g        P(post)
    0.30         3.23           3.23       8.73e-02
    0.10         9.97           9.97       9.97e-03
    0.03        33.32          33.31       9.00e-04
    0.01       100.00          99.75       1.00e-04
```

A spin pre-selected at +45 degrees and post-selected nearly orthogonal has a weak value of 100, and a simulated weak pointer reads 99.75. The price is that only 1 run in 10,000 survives the post-selection.

![weak](docs/weak.png)

Then the check that matters. Average the post-selected pointer over a complete set of possible futures, weighted by how often each occurs, and you get the ordinary expectation value every time:

```
future basis at 0.0 rad: conditional   1.000 and  -1.000, averaged 0.3090 (unconditioned 0.3090)
future basis at 0.7 rad: conditional   0.241 and  12.166, averaged 0.3090 (unconditioned 0.3090)
future basis at 1.3 rad: conditional  -0.447 and   1.504, averaged 0.3090 (unconditioned 0.3090)
```

The choice of future changes what the selected sub-ensembles look like, sometimes wildly, and never changes the past as a whole. The three-box paradox comes out as expected too: the ball is certainly in box 1 if you open box 1, certainly in box 2 if you open box 2, and in box 3 with probability 1/5 if you open box 3.

## What this does and does not show

It shows that the look of a future that steers its past can come entirely from selecting histories by their endings, and that the look gets stronger when early advantages lock in. It does not show that capital, or anything else, is steered by its future, and it does not predict that any real economy reaches a machinic end state. The parameters are chosen to give a mix of endings, not fitted to data.

## Interactive explorer

[explorer/index.html](explorer/index.html) is a single page that runs the same model in the browser. Open the file in any browser; nothing needs installing. Switch regimes, change capture, sort the histories by how they end, and move the quantum sliders.

<img src="docs/explorer-fan.png" alt="Explorer: fan of self-modifying histories sorted by ending, 39 percent reach the end state" width="820">

<img src="docs/explorer-readability.png" alt="Explorer: how early the ending can be read, with capture on and off" width="820">

<img src="docs/explorer-quantum.png" alt="Explorer: weak value of 42.7 and the no-signal check averaging to 0.309" width="820">

The page draws 700 histories per run with its own random number generator, so its figures differ slightly from the Python results above. Run with 4,000 histories, it gives about 39% reaching the end state against 37.7% here, and the same step 145 for the capture-off curve to pass 0.8.

## Use

```
python -m unittest discover -s tests -t .
python -m telos summary
python -m telos teleology            # add --capture 0 to switch capture off
python -m telos boxes
python -m telos weak
python -m telos plot                 # needs matplotlib
```

Needs Python 3.10 or later and NumPy.

## Background

- Staley, I. (2026). Final-State Constraints and Informational Pruning in Quantum Histories. International Journal of Quantum Foundations, 12, 719-737. https://doi.org/10.5281/zenodo.19512844
- Staley, I. Admissibility Transitions in Self-Optimizing Capital: A Structural Identification of Financial Infrastructure with Advanced AI Capability Trajectories. Manuscript.
- Aharonov, Y., Bergmann, P. G., and Lebowitz, J. L. (1964). Time symmetry in the quantum process of measurement. Physical Review, 134(6B), B1410.
- Aharonov, Y., Albert, D. Z., and Vaidman, L. (1988). How the result of a measurement of a component of the spin of a spin-1/2 particle can turn out to be 100. Physical Review Letters, 60(14), 1351.
- Aharonov, Y., and Vaidman, L. (1991). Complete description of a quantum system at a given time. Journal of Physics A, 24(10), 2315.

## License

MIT. Ian Staley.
