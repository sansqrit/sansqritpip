import sansqrit as sq

opf = sq.functions.optimal_power_flow(
    buses=["north", "city", "south"],
    lines=[("north", "city", 0.1, 60), ("city", "south", 0.1, 100), ("north", "south", 0.1, 100)],
    generators=[{"name": "hydro", "bus": "north", "pmax": 200, "cost": 10},
                {"name": "gas", "bus": "south", "pmax": 200, "cost": 30}],
    loads={"city": 150})
print(opf.summary())
print("dispatch", opf.solution["dispatch"], "LMP", opf.solution["lmp"], "congested", opf.solution["congested_lines"])

lp = sq.functions.linear_program([3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], sense="max", names=["chairs", "tables"])
print(lp.summary()); print("shadow prices", lp.solution["duals"])
