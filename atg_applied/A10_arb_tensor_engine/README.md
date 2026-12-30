# arb_tensor_engine 0.3.0

Signed paper: [PDF](paper/paper.pdf) · [LaTeX](paper/paper.tex)

Install the locked wheel in a compatible CPU environment and run the supplied tests from this directory:

~~~sh
python -m pip install ./dist/arb_tensor_engine-0.3.0-py3-none-any.whl
PYTHONPATH=. python -m pytest -q ./tests
~~~

The original review certificate is retained in `evidence/`. Its anonymous-paper inputs are intentionally excluded. The release-wide integrity check verifies the signed files separately.
