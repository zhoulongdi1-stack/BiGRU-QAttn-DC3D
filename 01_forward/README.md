# Forward modelling

The forward modelling modules are organized by dataset.

1. `01_analytic_validation`: checks the SimPEG finite-volume response against
   the homogeneous half-space analytic solution.
2. `02_constant_background_3000`: generates 3,000 models with a 100 ohm m
   background and one to three spherical anomalies.
3. `03_random_medium_20000`: generates 20,000 models with correlated random
   backgrounds and six anomaly families.
4. `04_random_medium_64000`: generates 64,000 models across eight topographies
   and eight structure families. See the [run instructions](../README.md#14-multi-topography-random-medium-dataset-64000-models).

All paper training inputs contain 696 surface voltage observations. The
supervised targets are conductivity or log-conductivity values on the active
subsurface cells.
