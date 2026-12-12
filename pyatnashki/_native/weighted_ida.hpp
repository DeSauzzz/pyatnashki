// Weighted IDA* contours shared by root search and the saved A* frontier.
constexpr int weighted_max_depth = 256;
constexpr Cost no_bound = INT64_MAX;

struct IdaTables {
    const std::uint8_t *walking;
    const std::int16_t *edges;
    const Cost *weighted;
    const std::int8_t *weighted_shifts;
    std::array<const std::uint8_t *, 3> unit;
    const std::int8_t *unit_shifts, *reflected_shifts;
    const Flat *perimeter;
};
struct IdaWorkspace {
    State *keys;
    Cost *paid;
    std::int32_t *lengths, *stamps;
    State *proof_keys;
    std::int8_t *proof_previous;
    Cost *proof_bounds;
    std::int32_t mask, proof_mask;
};
struct IdaPrices {
    std::array<Cost, 4> costs;
    Cost a, b, divisor, inverse;
};
struct IdaLimit {
    Cost bound, cost_cap;
    std::int32_t stamp, nodes, check_length;
};
struct IdaRoot {
    State state, key;
    Cost cost, projected;
    std::array<State, 2> unit;
    int blank, steps;
    std::array<int, 2> ids;
};

using ForestRow = std::array<State, 12>;

int unit_distance(State key, const std::array<const std::uint8_t *, 3> &tables) {
    constexpr State mask = (State(1) << 24) - 1;
    return tables[0][key & mask] + tables[1][(key >> 24) & mask] + tables[2][key >> 48];
}

IdaRoot initial_ida_root(State state, State key, int blank, int row, int col, const IdaTables &tables) {
    IdaRoot root{state, key, 0, 0, {}, blank, 0, {row, col}};
    for (int group = 0; group < 4; ++group) {
        root.projected += tables.weighted[65536 * group + ((key >> (16 * group)) & 65535)];
    }
    if (tables.unit[0]) {
        for (int cell = 0; cell < 16; ++cell) {
            if (int tile = tile_at(state, cell)) {
                root.unit[0] |= State(cell) << tables.unit_shifts[tile];
                root.unit[1] |= State((cell % 4) * 4 + cell / 4) << tables.reflected_shifts[tile];
            }
        }
    }
    return root;
}

Cost fixed_price_steps(int vertical, int horizontal, Cost offset, Cost budget, const IdaPrices &prices,
                       int steps) {
    const auto [costs, a, b, divisor, inverse] = prices;
    Cost denominator = 2 * divisor;
    Cost twice = 2 * budget - offset - divisor * (a * vertical + b * horizontal);
    if (twice < 0 || twice % denominator) {
        return -1;
    }

    // Once the axis minima are paid, count move pairs with a*x + b*y = remaining.
    Cost remaining = twice / denominator;
    Cost x = (remaining % b) * inverse % b;
    Cost rest = remaining - a * x;
    if (rest < 0) {
        return -1;
    }
    Cost y = rest / b;
    Cost first = x + y, last = first + (b - a) * (y / a);
    Cost minimum = std::min(first, last);
    Cost needed = std::max(0, (steps - vertical - horizontal + 1) / 2);
    if (needed > std::max(first, last)) {
        return -1;
    }
    if (needed > minimum) {
        Cost stride = std::abs(a - b);
        minimum += (needed - minimum + stride - 1) / stride * stride;
    }
    return vertical + horizontal + 2 * minimum;
}

struct IdaFrame {
    State state, key;
    Cost cost, projected;
    std::array<State, 2> unit;
    std::array<int, 2> ids;
    int blank, direction;
    Move move;
};

template <bool Unit, bool Proofs, bool Length>
Result weighted_contour(const IdaRoot &root, const IdaTables &tables, const IdaWorkspace &work,
                        const IdaPrices &prices, const IdaLimit &limit, Move *out) {
    const auto &costs = prices.costs;
    const Cost vertical_pair = costs[0] + costs[1], horizontal_pair = costs[2] + costs[3];
    const Cost cheapest = std::min(vertical_pair, horizontal_pair);
    std::array<IdaFrame, weighted_max_depth + 1> frames;
    std::array<Cost, Proofs ? weighted_max_depth + 1 : 0> branch_bounds;
    std::array<int, Proofs ? weighted_max_depth + 1 : 0> proof_slots;
    frames[0] = {root.state, root.key, 0, root.projected, root.unit, root.ids, root.blank, -1, 0};
    int depth = 0, expanded = 0;
    Cost next_bound = no_bound;
    auto merge_bound = [&](Cost value) {
        if constexpr (Proofs) {
            if (depth && branch_bounds[depth - 1] >= 0) {
                branch_bounds[depth - 1] = std::min(branch_bounds[depth - 1], value);
            }
        }
    };

    while (depth >= 0) {
        auto &frame = frames[depth];
        int blank = frame.blank;
        int previous = depth ? frames[depth - 1].blank : -1;
        if (frame.direction < 0) {
            if (expanded >= limit.nodes) {
                return {next_bound, LIMIT, expanded, 0};
            }
            if constexpr (Proofs) {
                State hash = (frame.state ^ (frame.state >> 32) ^ State(previous + 1)) * 0x9e3779b97f4a7c15ULL;
                int slot = (hash >> 16) & work.proof_mask;
                proof_slots[depth] = slot;
                Cost rest = work.proof_bounds[slot];
                if (rest > std::max(Cost(0), limit.bound - frame.cost) &&
                    work.proof_keys[slot] == frame.state && work.proof_previous[slot] == previous) {
                    Cost estimate = frame.cost + std::min(rest, no_bound - frame.cost);
                    next_bound = std::min(next_bound, estimate);
                    merge_bound(estimate);
                    --depth;
                    continue;
                }
                branch_bounds[depth] = no_bound;
            }

            Label tail = tables.perimeter->get(frame.state);
            Cost estimate;
            int steps = tail.depth;
            int v = 0, h = 0;
            Cost offset = 0;
            if (tail.cost >= 0) {
                estimate = frame.cost + tail.cost;
            } else {
                v = tables.walking[frame.ids[0]];
                h = tables.walking[frame.ids[1]];
                steps = v + h;
                if constexpr (Unit) {
                    steps = std::max({steps, unit_distance(frame.unit[0], tables.unit),
                                      unit_distance(frame.unit[1], tables.unit)});
                }
                offset = (blank / 4 - 3) * (costs[1] - costs[0]) + (blank % 4 - 3) * (costs[3] - costs[2]);
                Cost axes = vertical_pair * v + horizontal_pair * h + cheapest * (steps - v - h);
                estimate = frame.cost + (std::max(axes, frame.projected) + offset) / 2;
            }
            if constexpr (Length) {
                if (estimate > limit.cost_cap || (tail.cost >= 0 && estimate != limit.cost_cap)) {
                    --depth;
                    continue;
                }
                Cost remaining = steps;
                if (tail.cost < 0) {
                    remaining = fixed_price_steps(v, h, offset, limit.cost_cap - frame.cost, prices, steps);
                    if (remaining < 0) {
                        --depth;
                        continue;
                    }
                }
                estimate = depth + remaining;
            }
            if (estimate > limit.bound) {
                next_bound = std::min(next_bound, estimate);
                merge_bound(estimate);
                --depth;
                continue;
            }
            if (frame.state == GOAL || tail.cost >= 0) {
                for (int i = 1; i <= depth; ++i) {
                    out[i - 1] = frames[i].move;
                }
                int length = depth;
                State state = frame.state;
                for (auto label = tail; label.cost >= 0 && label.parent != 255; label = tables.perimeter->get(state)) {
                    int direction = label.parent, dest = neighbors[blank][direction], tile = tile_at(state, dest);
                    out[length++] = Move((tile << 2) | direction);
                    state = slide(state, tile, dest, blank);
                    blank = dest;
                }
                return {frame.cost + std::max(Cost(0), tail.cost), SOLVED, expanded, length};
            }

            State hash = (frame.state ^ (frame.state >> 32)) * 0xbf58476d1ce4e5b9ULL;
            int slot = (hash >> 16) & work.mask;
            const Rank label{root.cost + frame.cost, root.steps + depth};
            if (work.stamps[slot] == limit.stamp && work.keys[slot] == frame.state &&
                Rank(work.paid[slot], work.lengths[slot]) <= label) {
                merge_bound(-1);
                --depth;
                continue;
            }
            if (depth == weighted_max_depth) {
                return {next_bound, LIMIT, expanded, 0};
            }
            work.keys[slot] = frame.state;
            work.paid[slot] = label.first;
            work.lengths[slot] = label.second;
            work.stamps[slot] = limit.stamp;
            ++expanded;
            frame.direction = 0;
        }

        if (frame.direction == 4) {
            if constexpr (Proofs) {
                Cost estimate = branch_bounds[depth];
                if (limit.bound < estimate && estimate < no_bound) {
                    int slot = proof_slots[depth];
                    work.proof_keys[slot] = frame.state;
                    work.proof_previous[slot] = previous;
                    work.proof_bounds[slot] = estimate - frame.cost;
                }
                merge_bound(estimate);
            }
            --depth;
            continue;
        }
        int direction = frame.direction++, dest = neighbors[blank][direction];
        if (dest < 0 || dest == previous) {
            continue;
        }
        int tile = tile_at(frame.state, dest), delta = blank ^ dest;
        auto &child = frames[++depth];
        child.state = slide(frame.state, tile, dest, blank);
        int shift = tables.weighted_shifts[tile];
        int group = shift / 16, group_shift = 16 * group, offset = 65536 * group;
        child.key = frame.key ^ (State(delta) << shift);
        child.projected = frame.projected + tables.weighted[offset + ((child.key >> group_shift) & 65535)] -
                          tables.weighted[offset + ((frame.key >> group_shift) & 65535)];
        if constexpr (Unit) {
            int transposed = (delta % 4) * 4 + delta / 4;
            child.unit[0] = frame.unit[0] ^ (State(delta) << tables.unit_shifts[tile]);
            child.unit[1] = frame.unit[1] ^ (State(transposed) << tables.reflected_shifts[tile]);
        }
        int axis = direction / 2, target = axis ? (tile - 1) % 4 : (tile - 1) / 4;
        child.ids[axis] = tables.edges[8 * frame.ids[axis] + 4 * (direction % 2) + target];
        child.ids[axis ^ 1] = frame.ids[axis ^ 1];
        child.move = Move((tile << 2) | direction);
        child.blank = dest;
        child.cost = frame.cost + costs[direction];
        child.direction = -1;
    }
    return {next_bound, NOT_FOUND, expanded, 0};
}

template <bool Unit, bool Proofs>
Result weighted_ida_phase(const IdaRoot &root, const IdaTables &tables, const IdaWorkspace &workspace,
                          const IdaPrices &prices, const IdaLimit &limit, Move *moves) {
    if (limit.check_length) {
        return weighted_contour<Unit, Proofs, true>(root, tables, workspace, prices, limit, moves);
    }
    return weighted_contour<Unit, Proofs, false>(root, tables, workspace, prices, limit, moves);
}

extern "C" Result run_weighted_ida(State state, State key, std::int32_t blank, std::int32_t row, std::int32_t col,
                                   const IdaTables *tables, const IdaWorkspace *workspace, const IdaPrices *prices,
                                   const IdaLimit *limit, Move *moves) noexcept {
    auto root = initial_ida_root(state, key, blank, row, col, *tables);
    // Proof bounds belong to cost contours, not to the subsequent length search.
    bool proofs = workspace->proof_bounds && !limit->check_length;
    if (!tables->unit[0]) {
        return proofs
            ? weighted_ida_phase<false, true>(root, *tables, *workspace, *prices, *limit, moves)
            : weighted_ida_phase<false, false>(root, *tables, *workspace, *prices, *limit, moves);
    }
    return proofs
        ? weighted_ida_phase<true, true>(root, *tables, *workspace, *prices, *limit, moves)
        : weighted_ida_phase<true, false>(root, *tables, *workspace, *prices, *limit, moves);
}

extern "C" Result run_weighted_forest(ForestRow *rows, std::int32_t count, const IdaTables *tables,
                                      const IdaWorkspace *workspace, const IdaPrices *prices, const IdaLimit *limit,
                                      Move *moves, std::int32_t sort_roots, std::int32_t *winner) noexcept {
    if (sort_roots) {
        // Lexicographic order is the same as for the nonnegative Numba root labels.
        std::sort(rows, rows + count);
    }
    int total = 0;
    Cost next_bound = no_bound;
    for (int i = 0; i < count; ++i) {
        const auto &[priority, steps, state, blank, cost, depth, row, col, key, projection, unit, reflected] = rows[i];
        if (limit->check_length && Cost(priority) > limit->cost_cap) {
            break;
        }
        Cost lower = limit->check_length ? steps : priority;
        if (lower > limit->bound) {
            next_bound = std::min(next_bound, lower);
            if (!limit->check_length) {
                break;
            }
            continue;
        }
        Cost prefix = limit->check_length ? depth : cost;
        IdaLimit local{limit->bound - prefix, limit->cost_cap - Cost(cost),
                       limit->stamp, limit->nodes - total, limit->check_length};
        IdaRoot root{state, key, Cost(cost), Cost(projection), {unit, reflected},
                     int(blank), int(depth), {int(row), int(col)}};
        auto suffix = tables->unit[0]
            ? weighted_ida_phase<true, false>(root, *tables, *workspace, *prices, local, moves)
            : weighted_ida_phase<false, false>(root, *tables, *workspace, *prices, local, moves);
        total += suffix.expanded;
        if (suffix.code == LIMIT) {
            return {next_bound, LIMIT, total, 0};
        }
        if (suffix.code == SOLVED) {
            *winner = i;
            return {Cost(cost) + suffix.lower, SOLVED, total, suffix.length};
        }
        if (suffix.lower < no_bound) {
            next_bound = std::min(next_bound, suffix.lower + prefix);
        }
    }
    return {next_bound, NOT_FOUND, total, 0};
}
