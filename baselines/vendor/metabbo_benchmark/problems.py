class BudgetExhausted(RuntimeError):
    """Normal termination after recording the final real objective queries.

    An oversized batch evaluates its remaining prefix and then raises. No
    fabricated fitness values, padded batches, or uncharged queries are used.
    """

    def __init__(self, budget: int, evaluations: int, requested: int) -> None:
        self.budget = budget
        self.evaluations = evaluations
        self.requested = requested
        super().__init__(
            f"Objective budget exhausted: {evaluations}/{budget} real FE "
            f"(requested batch size {requested})"
        )
