"""Vehicle routing from Python lists and from an Excel workbook (needs sansqrit[data] for Excel)."""
import sansqrit as sq

locations = [(0, 0), (2, 6), (5, 1), (6, 5), (8, 2), (1, 3), (7, 7)]
demands = [0, 2, 3, 1, 2, 2, 1]
r = sq.run("logistics.vehicle_routing", locations=locations, demands=demands, vehicles=[5, 5, 5],
           time_windows=[(0, 60)] + [(0, 40)] * 6, service_times=[0] + [1] * 6)
print(r.summary())
for route in r.solution["routes"]:
    print(route["vehicle"], route["stops"], "load", route["load"], "distance", route["distance"])

try:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = "orders"
    ws.append(["id", "x", "y", "demand"])
    for i, (x, y) in enumerate(locations):
        ws.append(["depot" if i == 0 else f"shop{i}", x, y, demands[i]])
    fl = wb.create_sheet("fleet"); fl.append(["vehicle", "capacity"])
    for k in range(3):
        fl.append([f"van{k + 1}", 5])
    wb.save("orders.xlsx")
    print(sq.run("logistics.vehicle_routing", data="orders.xlsx").summary())
except ImportError:
    print("install sansqrit[data] for Excel input")
