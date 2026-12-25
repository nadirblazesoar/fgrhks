"""
Parameter optimisation of the hand-crafted factor library (README Step 2).

Layout
    param_families  every factor family with its free parameters, its grid and the
                    hand-chosen baseline
    context         shared plumbing: periods, the single scoring function, the
                    orientation rule and the result directories
    grid            exhaustive search over the hand-chosen candidate values (B)
    random          random search inside the same bounds, repeated (C)
    learnable       learnable lag weights fitted by gradient descent (D / E)
    compare         cross-method comparison built from the stored summaries
    diagnose        coverage, sign flips, boundary hits, validation-to-test decay

Contract shared by every search
    * parameters are selected on the **validation** period only;
    * the factor orientation is fixed on the **training** period;
    * every candidate goes through `context.describe_factor`, so a number means the
      same thing regardless of which search produced it;
    * engines are pure: they return tables, and `experiments/run_*.py` decides
      where results go (always under results/optimization/<method>/).

Add a new search method as another module here, returning the same summary
columns, and it will appear in compare.py without further changes.
"""
