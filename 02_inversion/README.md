# BiGRU-QAttn inversion

- `01_constant_background_training` corresponds to the 3,000-model experiment.
- `02_random_medium_training` corresponds to the 20,000-model experiment.
- `splits` contains the fixed paper train/validation/test model identifiers.
- `train_qattn.py` is the compact unified command-line entry point.

The core network:

1. encodes each observation as a six-dimensional feature;
2. processes the 696-observation sequence with a two-layer bidirectional GRU;
3. forms global attentive, mean, and max contexts;
4. represents each active cell by its 3-D coordinates;
5. uses query attention and FiLM to decode log conductivity; and
6. trains with log-conductivity MSE and six-neighbour spatial smoothness.
