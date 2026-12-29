"""How each analysis of a life RePyability works out is computed
(``analysis_routes()``), from ``routes.model_route`` and ``mean_route``, as
a diagram's report takes a node's."""

from . import routes as r


class LifeRoutes:
    """``analysis_routes`` for a life: a node model with ``sf``, ``ff``,
    ``mean`` and ``random``."""

    def analysis_routes(self) -> r.AnalysisRoutes:
        """How each analysis of this life is worked out, found without
        running it: exactly, numerically, by simulation, or not at all.

        It depends on what the life is made of. A refusal's reason is the
        message the method raises.

        Returns
        -------
        AnalysisRoutes
            An [`AnalysisRoute`][repyability.AnalysisRoute] for each public
            analysis, by method name.

        Examples
        --------
        One unit running and one waiting is worked out numerically. Three
        running with two warm spares that differ is only simulated:

        >>> import surpyval as surv
        >>> from repyability import StandbyModel
        >>> unit = surv.Weibull.from_params([100, 2])
        >>> pair = StandbyModel([unit] * 2)
        >>> pair.analysis_routes()["sf"].route
        'numerical'
        >>> spares = [surv.Weibull.from_params([80 + i, 2]) for i in range(6)]
        >>> nine = StandbyModel([unit] * 3 + spares, k=3, dormancy_factor=0.5)
        >>> routes = nine.analysis_routes()
        >>> routes["sf"].route, routes["random"].route
        ('refused', 'simulated')
        """
        return life_routes(self)


def life_routes(model) -> r.AnalysisRoutes:
    """The routes of the analyses ``model``'s class has."""
    route, how = r.model_route(model)
    reliability = _said(route, how)
    given = {
        **dict.fromkeys(("sf", "ff", "cs", "Hf", "hf"), reliability),
        "df": r.life_density_route(model),
        "mean": _said(*r.mean_route(model)),
        "qf": (
            reliability
            if route == r.REFUSED
            else r.AnalysisRoute(
                r.NUMERICAL,
                "The time at which the chance of having failed reaches the "
                "share asked for, by a search.",
            )
        ),
        "random": r.AnalysisRoute(
            r.SIMULATED,
            "Draws of its life, seeded or from numpy's global RNG.",
        ),
    }
    return r.AnalysisRoutes(
        {name: how for name, how in given.items() if hasattr(model, name)}
    )


def _said(route: str, how: str) -> r.AnalysisRoute:
    """The route of a value obtained as the phrase ``how`` says (a
    refusal's is its message)."""
    if route == r.REFUSED:
        return r.refused(how)
    return r.AnalysisRoute(route, f"{how[0].upper()}{how[1:]}.")
