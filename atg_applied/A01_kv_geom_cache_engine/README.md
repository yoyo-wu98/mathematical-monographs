# kv_geom_cache 0.4.0

Signed paper: [PDF](paper/paper.pdf) · [LaTeX](paper/paper.tex)

Install the locked wheel in a compatible CPU environment and run the supplied tests from this directory:

~~~sh
python -m pip install ./code/kv_geom_cache-0.4.0-py3-none-any.whl
cd code && python -B -m pytest -p no:cacheprovider -q --import-mode=importlib tests
~~~

The original review certificate is retained in `evidence/`. Its anonymous-paper inputs are intentionally excluded. The release-wide integrity check verifies the signed files separately.
