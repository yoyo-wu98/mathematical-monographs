# skip_cayley_ssm 0.3.0

Signed paper: [PDF](paper/paper.pdf) · [LaTeX](paper/paper.tex)

Install the locked wheel in a compatible CPU environment and run the supplied tests from this directory:

~~~sh
python -m pip install ./code/dist/skip_cayley_ssm-0.3.0-py3-none-any.whl
python -B -m pytest -p no:cacheprovider -q code/tests
~~~

The original review certificate is retained in `evidence/`. Its anonymous-paper inputs are intentionally excluded. The release-wide integrity check verifies the signed files separately.

See [the original usage notes](README.txt) for the benchmark protocol.
