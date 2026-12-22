def _destroy(routes, inst, destroy_num):
    ids = [i for r in routes for i in r[1:-1]]
    removed = random.sample(ids, min(destroy_num, len(ids)))
    gone = set(removed)
    partial = [[i for i in r if i not in gone] for r in routes]
    return [r for r in partial if len(r) > 2], removed

def _repair(routes, removed, inst):
    routes = [r[:] for r in routes]
    d = inst.distance
    for x in removed:
        best = None
        for k, r in enumerate(routes):
            if sum(inst.demand[i] for i in r) + inst.demand[x] > inst.vehicle_capacity:
                continue
            for j in range(1, len(r)):
                a, b = r[j-1], r[j]
                delta = d[a][x] + d[x][b] - d[a][b]
                if best and delta >= best[0]:
                    continue
                t = 0
                u = 0
                for v in r[1:j] + [x] + r[j:]:
                    t = max(t + inst.travel_time[u][v], inst.ready_time[v])
                    if t > inst.due_time[v] + 1e-8:
                        break
                    t += inst.service_time[v]
                    u = v
                else:
                    best = delta, k, j
        if best:
            routes[best[1]].insert(best[2], x)
        elif len(routes) < inst.max_vehicle_count:
            routes.append([0, x, 0])
        else:
            return None
    return routes
