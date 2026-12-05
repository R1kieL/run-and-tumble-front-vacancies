# When the ballistic front empties in a synchronously reset run-and-tumble gas

A particle can sit at the maximum kinematically allowed position as long as it keeps moving in its initial direction. In a gas of many particles, how far behind is the leader on the occasions when that position is vacant?

[Read the working manuscript](output/pdf/front_vacancies.pdf) · [LaTeX source](paper/front_vacancies.tex) · [Verification and figure code](verify.py)

## Model and results

All particles start at the origin after each common reset. They choose independent signs, move at speed $v$, and reverse at rate $\gamma$. The reset clock is independent of the particles. In a stationary snapshot taken at age $\tau$ since the most recent reset, the right ballistic front is at $v\tau$. Write $D$ for the lag behind it in units of $v/\gamma$, and put $L=\log(N/2)$.

| Reset clock | Behaviour of the lag conditional on a vacant right front |
| --- | --- |
| Poisson, rate $r$ | $LD$ has limiting survival $I_0(\sqrt{2y})^{-r/\gamma}$ at $y\geq0$. |
| Stretched-exponential intervals, exponent $0<\delta<1$ | The median is of order $L^{1-2\delta}$. It grows below $1/2$, shrinks above $1/2$, and has a finite positive limit at $1/2$. |
| Stationary age with regularly varying tail of index $-\beta<0$ | $D/L$ has limiting survival $(1+x+\sqrt{2x})^{-\beta}$ at $x\geq0$. |

With dimensionless full intervals of survival $\exp(-\sqrt{2s})$, the mean interval is one and the limiting conditional median of $D$ is $(\log 2)^2$. For Poisson resets with the same mean it is asymptotic to $1.63424533/L$. The manuscript gives finite-size one- and two-front probabilities, proofs for the three clock families, and the first finite-size correction for Poisson resets.

The calculations were developed with OpenAI Codex. This is a working manuscript for review. The previously studied population model, the stationary-age construction and the one-particle propagator are credited in the manuscript. The proposed contributions concern the vacant-front observable and its scaling laws.

## Reproduction

From this directory with Python 3.12, install the three pinned packages in a fresh virtual environment. These commands use PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py --figure
tectonic --outdir output/pdf paper/front_vacancies.tex
~~~

On a POSIX system the virtual-environment interpreter is `.venv/bin/python`. The numerical checks also run without the figure option. The manuscript builds directly from the bundled vector figures with Tectonic.

The verification program compares the propagator with an independent Poisson-switch-count and beta-occupation calculation. It checks finite-size probabilities by both age and last-reversal integration, tests the logarithmic correction, and samples 120,000 independent 100-particle gases for each of three matched-mean clocks. Seeds are fixed. Large-$N$ curves use numerical quadrature of finite-$N$ formulas. Simulated ensembles are identified in the captions.

## Citation and automated verification

[![Reproduce paper](https://github.com/R1kieL/run-and-tumble-front-vacancies/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/R1kieL/run-and-tumble-front-vacancies/actions/workflows/reproduce.yml?query=branch%3Amain)

**Manuscript.** *When the ballistic front empties in a synchronously reset run-and-tumble gas* (2026). AI-assisted working manuscript, v0.1. The manuscript has no author byline. [Versioned PDF](https://github.com/R1kieL/run-and-tumble-front-vacancies/blob/v0.1/output/pdf/front_vacancies.pdf) · [Manuscript BibTeX](CITATION.bib)

**Code.** GitHub’s **Cite this repository** exports the citation for the v0.1 verification code, credited to R1kieL. [Machine-readable citation](CITATION.cff)

On pushes to `main` and on pull requests, Actions runs the numerical checks, regenerates the vector figures, and compiles the paper from source. It compares the extracted text and every page rendered at 96 dpi with the committed PDF. A successful run provides the rebuilt manuscript, its SHA-256 checksum and the build environment for 30 days. The versioned PDF above remains available independently of these runs.

## License

The manuscript, its LaTeX source, the original figures, and the documentation are licensed under CC BY 4.0, with attribution to R1kieL. The Python verification and figure-generation code is licensed under the MIT License. [Full license terms](LICENSE)
