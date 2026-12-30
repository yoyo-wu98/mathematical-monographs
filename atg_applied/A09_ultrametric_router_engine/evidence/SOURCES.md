# Primary-source audit

- [Hooper et al., Multipole Attention, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/file/359f442022ef31bcd9e41959576107ef-Paper-Conference.pdf): hierarchical centroids and approximate contributions from unselected clusters already exist. The readout uses only selected values. Detection stores a scalar alignment statistic computed at build.
- [Roy et al., TACL 2021](https://aclanthology.org/2021.tacl-1.4/) use online k-means routing. A single cut and static Lloyd clusters are controls, not reproductions.
- [Xiao et al., ICLR 2024](https://arxiv.org/abs/2309.17453): initial plus recent KV for streaming. Synthetic windows do not test learned sinks.
- [Jordan and Jacobs, 1994](https://www2.bcs.rochester.edu/sites/robbie/jordanjacobs.nc94.pdf) describe nested gates; [Shazeer et al., 2017](https://arxiv.org/pdf/1701.06538) use hierarchical sparse gates. Global top-2 at leaves differs from top-2 per stage.
- [Fedus, Zoph and Shazeer, JMLR 2022](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf): adapt the top-1 load fraction to two assignments per token, retaining full router probabilities.
- [Wang et al., 2024](https://arxiv.org/pdf/2408.15664): ranking bias with a sign update. Freeze at evaluation; no Sinkhorn solver.
- [Gemma Team, 2024](https://arxiv.org/pdf/2408.00118): smooth c*tanh(z/c) logits. By monotonicity this cap alone preserves flat top-k in real arithmetic.
- [Ribeiro, Riedi and Baraniuk, 2006](https://arxiv.org/abs/math/0611191): symmetric positive progression admits uniform sampling; recursive water filling is prior art.

## Corpus

- Jane Austen, *Pride and Prejudice* (1813), [text no. 1342, plain UTF-8 edition](https://www.gutenberg.org/ebooks/1342).
  Transcription: Chuck Greif and the Online Distributed Proofreading Team.
  Catalog status: public domain in the USA. This is an edition excerpt, not cleaned novel-only prose. Front matter,
  host framing and trailing material are excluded, but illustration tags and inline
  publisher notices remain. In train/validation/test the literal words Illustration
  and Copyright occur 112/16/18 and 26/3/3 times; 59/1/9 retained 65-byte blocks
  contain at least one complete marker. These edition credits were not removed.
  Source download: 772479 bytes, SHA-256 db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883.
  Replace CRLF with LF, take bytes [35711,738948), decode UTF-8. Starting at the first sentence of chapter I,
  slice Unicode characters [0,450000), [450000,540000), [540000,650000) and encode UTF-8.
  The three text files in corpus/ are authoritative for offline replay; no redownload or external data cache is needed.
  code/protocol.py specifies the 65-byte block sampling.
