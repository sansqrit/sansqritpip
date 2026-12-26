"""Two functions run as one recipe, with their versions pinned.

The budget comes from the first step and feeds the second.
"""
import sansqrit as sq

recipe = sq.Recipe("plan-and-pack", "1.0", [
    sq.Step("budget", "optimization.linear_program", {"c": [1], "A_ub": [[2]], "b_ub": {"$input": "money"},
                                                      "sense": "max", "names": ["kg"]}),
    sq.Step("pack", "optimization.knapsack", {"values": {"$input": "values"}, "weights": {"$input": "weights"},
                                              "capacity": {"$step": "budget", "path": "solution.x.kg"}}),
]).pin()
pins = recipe.resolve()
out = recipe.run(money=[14], values=[3, 5, 6], weights=[2, 4, 5])

assert set(pins) == {"budget", "pack"} and all("@" in v for v in pins.values())
assert out.results["budget"].objective == 7
assert out.results["pack"].objective == 9  # capacity 7: the items of weight 2 and 5
assert sorted(out.results["pack"].solution["selected"]) == ["item0", "item2"]
assert out.results["budget"].passport.verified and out.results["pack"].passport.verified
print(pins, out.results["pack"].solution["selected"])
