// C ABI for the optional Python backend. Search policy and tie-breaking mirror search.py and ida_pdb.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using State = std::uint64_t;
using Cost = std::int64_t;
using Move = std::int16_t;
using Progress = std::int32_t (*)(const Move *, std::int32_t, std::int32_t, Cost);
using Rank = std::pair<Cost, std::int64_t>;
constexpr State GOAL = 0x0FEDCBA987654321;
constexpr int SOLVED = 0, LIMIT = 1, NOT_FOUND = 2;
constexpr int blank_bits = 14, detour_shift = 16, walk_shift = 21, id_bits = 15, axis_bits = 6;
constexpr int terminal = 16, id_mask = (1 << id_bits) - 1;
constexpr int goal_tiles[] = {12, 15};
constexpr auto neighbors = [] {
    std::array<std::array<int, 4>, 16> grid{};
    for (int p = 0; p < 16; ++p) {
        grid[p] = {p < 12 ? p + 4 : -1, p >= 4 ? p - 4 : -1, p % 4 < 3 ? p + 1 : -1, p % 4 ? p - 1 : -1};
    }
    return grid;
}();

int tile_at(State state, int cell) { return (state >> (4 * cell)) & 15; }
State slide(State state, int tile, int origin, int target) {
    return state ^ ((State(tile) << (4 * origin)) | (State(tile) << (4 * target)));
}
State mix(State state) {
    State key = (state ^ (state >> 32)) * 0xbf58476d1ce4e5b9ULL;
    return key ^ (key >> 31);
}
struct Hash {
    std::size_t operator()(State s) const { return mix(s); }
};
struct Label {
    Cost cost = -1;
    int depth = 0;
    std::uint8_t parent = 255;
};
struct Flat {
    int limit, capacity;
    std::vector<std::uint32_t> slots;
    std::vector<State> states;
    std::vector<Cost> costs;
    std::vector<std::uint32_t> depths;
    std::vector<std::uint8_t> parents;

    explicit Flat(int max_nodes) : limit(max_nodes), capacity(std::min(32768, std::max(1, limit))) {
        resize_storage();
    }
    void resize_storage() {
        std::size_t sz = 1;
        while (sz <= std::size_t(capacity) * 4 / 3) {
            sz *= 2;
        }
        slots.assign(sz, 0);
        states.reserve(capacity);
        costs.reserve(capacity);
        depths.reserve(capacity);
        parents.reserve(capacity);
        for (std::size_t i = 0; i < states.size(); ++i) {
            slots[slot(states[i])] = i + 1;
        }
    }
    std::size_t slot(State s) const {
        const std::size_t mask = slots.size() - 1;
        std::size_t i = mix(s) & mask;
        while (slots[i] && states[slots[i] - 1] != s) {
            i = (i + 1) & mask;
        }
        return i;
    }
    Label get(State s) const {
        if (int i = int(slots[slot(s)]) - 1; i >= 0) {
            return {costs[i], int(depths[i]), parents[i]};
        }
        return {};
    }
    void save(State s, Cost c, int d, std::uint8_t p) {
        auto index = slot(s);
        if (int i = int(slots[index]) - 1; i >= 0) {
            costs[i] = c;
            depths[i] = d;
            parents[i] = p;
            return;
        }
        if (states.size() == std::size_t(capacity)) {
            capacity = std::min(capacity * 2, limit);
            resize_storage();
            index = slot(s);
        }
        states.push_back(s);
        costs.push_back(c);
        depths.push_back(d);
        parents.push_back(p);
        slots[index] = states.size();
    }
    int size() const { return states.size(); }
};
struct Map {
    std::unordered_map<State, Label, Hash> data;
    explicit Map(int) {}
    Label get(State s) const {
        auto it = data.find(s);
        return it == data.end() ? Label{} : it->second;
    }
    void save(State s, Cost c, int d, std::uint8_t p) { data[s] = {c, d, p}; }
    int size() const { return data.size(); }
};

struct Tables {
    const std::uint8_t *conflicts;
    const std::uint8_t *wd;
    const std::int16_t *wd_edges;
    const std::int64_t *weighted;
    const std::int8_t *weighted_shifts;
    const std::uint8_t *pdb0;
    const std::uint8_t *pdb1;
    const std::uint8_t *pdb2;
    const std::int8_t *groups;
    const std::int8_t *shifts;
    const void *perimeter;
};
struct Options {
    std::array<Cost, 4> costs;
    State pdb_key;
    Cost cutoff_cost, cutoff_steps;
    std::int32_t blank, limit, row_id, col_id, weight, keep, phase, storage;
};
struct Result {
    Cost lower;
    std::int32_t code, expanded, length;
};
constexpr std::int32_t FALLBACK = -1;

extern "C" std::int32_t search_abi_version() noexcept { return 1; }

int detours(State state, int axis, int line, const std::uint8_t *conflicts) {
    if (axis == 0) {
        return (conflicts[(state >> (16 * line)) & 65535] >> (2 * line)) & 3;
    }
    State col = state >> (4 * line);
    auto key = (col & 15) | ((col >> 12) & 240) | ((col >> 24) & 3840) | ((col >> 36) & 61440);
    return (conflicts[65536 + key] >> (2 * line)) & 3;
}
std::pair<int, Cost> walking_extra(Cost projection, const std::uint8_t *wd, const std::array<Cost, 2> &pair,
                                   int bonus) {
    int v = std::max(0, int(wd[projection & id_mask]) - int((projection >> (2 * id_bits)) & 63)) / 2;
    int h = std::max(0, int(wd[(projection >> id_bits) & id_mask]) -
                            int(projection >> (2 * id_bits + axis_bits))) /
            2;
    if (v || h) {
        return {2 * (v + h), v * pair[0] + h * pair[1]};
    }
    return {2 * bonus, std::min(pair[0], pair[1]) * bonus};
}
int unit_shift(int tile, const Tables &tables) { return 24 * tables.groups[tile] + tables.shifts[tile]; }

State unit_pdb_key(State state, const Tables &tables) {
    State key = 0;
    for (int cell = 0; cell < 16; ++cell) {
        int tile = tile_at(state, cell);
        if (tile) {
            key |= State(cell) << unit_shift(tile, tables);
        }
    }
    return key;
}

Cost combine(State key, int steps, Cost cost, Cost cheapest, const Tables &t) {
    if (!steps) {
        return cost;
    }
    constexpr State mask = (State(1) << 24) - 1;
    int estimate = t.pdb0[key & mask] + t.pdb1[(key >> 24) & mask] + t.pdb2[key >> 48];
    return cost + cheapest * ((std::max(0, estimate - steps) + 1) / 2);
}
Cost direction_cost(Cost cost, int blank, const std::array<Cost, 4> &prices) {
    return (cost + (blank / 4 - 3) * (prices[1] - prices[0]) + (blank % 4 - 3) * (prices[3] - prices[2])) / 2;
}

extern "C" void *prepare_perimeter(const State *keys, const Cost *values, std::int32_t n) noexcept {
    try {
        auto table = std::make_unique<Flat>(n);
        for (int i = 0; i < n; ++i) {
            table->save(keys[i], values[3 * i], int(values[3 * i + 1]), std::uint8_t(values[3 * i + 2]));
        }
        return table.release();
    } catch (const std::exception &) {
        return nullptr;
    }
}

extern "C" void free_perimeter(void *table) noexcept { delete static_cast<Flat *>(table); }

template <class Store>
std::vector<Move> route(const Store &store, State state, int blank, const Flat *table) {
    std::vector<Move> moves;
    State saved = state;
    int saved_blank = blank;
    for (auto label = store.get(state).parent; label != 255; label = store.get(state).parent) {

        int from = label >> 2, direction = label & 3, tile = tile_at(state, from);
        moves.push_back(Move((tile << 2) | direction));
        state = slide(state, tile, blank, from);
        blank = from;
    }
    std::reverse(moves.begin(), moves.end());
    if (table) {
        state = saved;
        blank = saved_blank;
        for (auto tail = table->get(state); tail.cost >= 0 && tail.parent != 255; tail = table->get(state)) {
            int d = tail.parent, dest = neighbors[blank][d], tile = tile_at(state, dest);
            moves.push_back(Move((tile << 2) | d));
            state = slide(state, tile, dest, blank);
            blank = dest;
        }
    }
    return moves;
}

template <bool Weighted, bool Unit> struct Entry {
    Cost priority, steps, neg_depth, cost;
    State state, packed;
    std::conditional_t<Weighted, std::tuple<Cost, State, Cost>, std::tuple<>> projection;
    [[no_unique_address]] std::conditional_t<Unit, State, std::tuple<>> unit_key;
    auto operator<=>(const Entry &) const = default;
    Entry(Cost p, Cost s, Cost n, Cost c, State b, State l, Cost base, State key, Cost pcost, State unit)
        : priority(p), steps(s), neg_depth(n), cost(c), state(b), packed(l) {
        if constexpr (Weighted) {
            projection = {base, key, pcost};
        }
        if constexpr (Unit) {
            unit_key = unit;
        }
    }
};

template <class Store, bool Weighted, bool Unit>
Result astar(State start, const Options &opts, const Tables &t, Move *output, int capacity, Progress progress) {
    const auto &costs = opts.costs;
    const auto *perim = static_cast<const Flat *>(t.perimeter);
    const std::array<Cost, 2> pair = {costs[0] + costs[1], costs[2] + costs[3]};
    Cost cheapest = std::min(pair[0], pair[1]), initial_cost = 0;
    int blank = opts.blank, initial_steps = 0, vertical = 0, flags = 0, conflicts = 0;
    for (int p = 0; p < 16; ++p) {
        int tile = tile_at(start, p);
        if (!tile) {
            continue;
        }
        int tr = (tile - 1) / 4, tc = (tile - 1) % 4;
        if (tile == 12 && p / 4 != 3) {
            flags |= 1;
        }
        if (tile == 15 && p % 4 != 3) {
            flags |= 2;
        }
        int dr = tr - p / 4, dc = tc - p % 4;
        vertical += std::abs(dr);
        initial_steps += std::abs(dr) + std::abs(dc);
        initial_cost += std::abs(dr) * costs[dr > 0] + std::abs(dc) * costs[2 + (dc > 0)];
    }
    for (int axis = 0; axis < 2; ++axis) {
        for (int line = 0; line < 4; ++line) {
            int d = detours(start, axis, line, t.conflicts);
            conflicts += d;
            initial_steps += 2 * d;
            initial_cost += pair[axis] * d;
            if (!axis) {
                vertical += 2 * d;
            }
        }
    }
    int bonus = initial_steps > 0 && !conflicts && flags == 3;
    State packed = blank | (flags << blank_bits) | (conflicts << detour_shift);
    std::pair<int, Cost> extra = {2 * bonus, cheapest * bonus};
    {
        Cost projection = opts.row_id | (opts.col_id << id_bits);
        projection |= Cost(vertical) << (2 * id_bits);
        projection |= Cost(initial_steps - vertical) << (2 * id_bits + axis_bits);
        packed |= State(projection) << walk_shift;
        extra = walking_extra(projection, t.wd, pair, bonus);
    }
    Store best(opts.limit);
    best.save(start, 0, 0, 255);
    int expanded = 0;
    auto finish = [&](int code, Cost lower, std::vector<Move> moves) {
        if (moves.size() > std::size_t(capacity)) {
            return Result{0, FALLBACK, expanded, 0};
        }
        std::copy(moves.begin(), moves.end(), output);
        return Result{lower, code, expanded, int(moves.size())};
    };
    if (perim) {
        if (auto label = perim->get(start); label.cost >= 0) {
            return finish(SOLVED, label.cost, route(best, start, blank, perim));
        }
    }
    Cost first_cost = initial_cost + extra.second, priority = first_cost;
    int first_steps = initial_steps + extra.first;
    State pdb_key = opts.pdb_key;
    Cost projection_cost = 0;
    if constexpr (Weighted) {
        for (int g = 0; g < 4; ++g) {
            projection_cost += t.weighted[65536 * g + ((pdb_key >> (16 * g)) & 65535)];
        }
        priority = std::max(priority, direction_cost(projection_cost, blank, costs));
    }
    State unit_key = 0;
    if constexpr (Unit) {
        unit_key = unit_pdb_key(start, t);
        priority = std::max(priority, combine(unit_key, first_steps, first_cost, cheapest, t));
    }
    Cost initial_lower = priority;
    int weight = opts.phase ? 3 : opts.weight, switch_at = opts.phase;
    using Item = Entry<Weighted, Unit>;
    std::vector<Item> queue;
    queue.emplace_back(priority * weight, first_steps * weight, 0, 0, start, packed, first_cost * weight,
                       pdb_key, projection_cost, unit_key);
    const auto compare = std::greater<Item>{};
    State saved_goal = start;
    int saved_blank = 15, saved_steps = 0;
    Cost saved_cost = -1;
    Rank cutoff = {opts.cutoff_cost, opts.cutoff_steps};
    bool has_cutoff = opts.cutoff_cost >= 0;
    std::vector<Move> saved_moves;
    Rank reported = has_cutoff ? cutoff : Rank(INT64_MAX, INT64_MAX);
    auto publish = [&](const std::vector<Move> &moves, Rank rank) {
        if (!progress || rank >= reported) {
            return false;
        }
        reported = rank;
        return progress(moves.data(), moves.size(), expanded, std::min(initial_lower, rank.first)) != 0;
    };
    auto at_limit = [&](Cost lb) {
        if (opts.phase) {
            return finish(LIMIT, weight == 1 ? lb : initial_lower, saved_moves);
        }
        if (opts.keep && saved_goal != start) {
            return finish(LIMIT, lb, route(best, saved_goal, saved_blank, perim));
        }
        return finish(LIMIT, lb, {});
    };
    while (!queue.empty()) {
        if (opts.phase && weight > 1 && expanded >= switch_at) {
            for (auto &e : queue) {
                e.priority = e.cost + (weight - 1) * ((e.priority - e.cost) / weight);
                e.steps = (weight - 1) * ((e.steps + e.neg_depth) / weight) - e.neg_depth;
                if constexpr (Weighted) {
                    auto &f = std::get<0>(e.projection);
                    f = e.cost + (weight - 1) * ((f - e.cost) / weight);
                }
            }
            std::make_heap(queue.begin(), queue.end(), compare);
            --weight;
            switch_at = expanded + opts.phase;
        }
        std::pop_heap(queue.begin(), queue.end(), compare);
        Item entry = queue.back();
        queue.pop_back();
        priority = entry.priority;
        Cost f_cost = priority, cost = entry.cost;
        int f_steps = entry.steps;
        State state = entry.state;
        packed = entry.packed;
        if constexpr (Weighted) {
            std::tie(f_cost, pdb_key, projection_cost) = entry.projection;
        }
        if constexpr (Unit) {
            unit_key = entry.unit_key;
        }
        blank = packed & ((1 << blank_bits) - 1);
        bool is_terminal = perim && (blank & terminal);
        if (perim) {
            blank &= 15;
        }
        auto label = best.get(state);
        int depth = label.depth;
        if (cost != label.cost || -entry.neg_depth != depth) {
            continue;
        }
        if (weight > 1) {
            f_cost = cost + (f_cost - cost) / weight;
            f_steps = depth + (f_steps - depth) / weight;
            priority = cost + (priority - cost) / weight;
        }
        if (has_cutoff && Rank(priority, f_steps) >= cutoff) {
            if (!opts.phase || weight == 1) {
                break;
            }
            continue;
        }
        if (f_steps == depth || is_terminal) {
            return finish(SOLVED, f_cost, route(best, state, blank, perim));
        }
        ++expanded;
        flags = (packed >> blank_bits) & 3;
        conflicts = (packed >> detour_shift) & 31;
        Cost projection = packed >> walk_shift;
        bonus = !conflicts && flags == 3;
        extra = {2 * bonus, cheapest * bonus};
        extra = walking_extra(projection, t.wd, pair, bonus);
        int base_steps = f_steps - extra.first;
        Cost base_cost = f_cost - extra.second;
        for (int direction = 0; direction < 4; ++direction) {
            int dest = neighbors[blank][direction];
            if (dest < 0 || (label.parent != 255 && dest == (label.parent >> 2))) {
                continue;
            }
            int tile = tile_at(state, dest), next_depth = depth + 1;
            State successor = slide(state, tile, dest, blank);
            Cost next_cost = cost + costs[direction];
            Label existing = best.get(successor);
            if (existing.cost >= 0) {
                if (Rank(next_cost, next_depth) >= Rank(existing.cost, existing.depth)) {
                    continue;
                }
            } else if (!has_cutoff && best.size() >= opts.limit) {
                return at_limit(priority);
            }
            int axis = direction / 2;
            int target = axis ? (tile - 1) % 4 : (tile - 1) / 4;
            int before = axis ? dest % 4 : dest / 4;
            int after = axis ? blank % 4 : blank / 4;
            int difference = int(std::abs(target - after) > std::abs(target - before));
            int detour_change = 0;
            if (target == before || target == after) {
                detour_change =
                    detours(successor, axis, target, t.conflicts) - detours(state, axis, target, t.conflicts);
            }
            difference += detour_change;
            int next_flags = flags;
            if (tile == goal_tiles[axis]) {
                next_flags = (flags & ~(1 << axis)) | ((after != 3) << axis);
            }
            int next_detours = conflicts + detour_change;
            State next_packed = dest | (next_flags << blank_bits) | (next_detours << detour_shift);
            int next_steps = base_steps + 2 * difference;
            int next_bonus = (next_steps > next_depth && !next_detours && next_flags == 3);
            extra = {2 * next_bonus, cheapest * next_bonus};
            {
                int id_shift = id_bits * axis;
                int id = (projection >> id_shift) & id_mask;
                int next_id = t.wd_edges[8 * id + 4 * (direction & 1) + target];
                Cost next_proj = projection + Cost(next_id - id) * (Cost(1) << id_shift);
                int steps_shift = 2 * id_bits + axis_bits * axis;
                next_proj += Cost(2 * difference - 1) * (Cost(1) << steps_shift);
                next_packed |= State(next_proj) << walk_shift;
                extra = walking_extra(next_proj, t.wd, pair, next_bonus);
            }
            Cost estimated = base_cost + pair[axis] * difference + extra.second;
            int estimated_steps = next_steps + extra.first;
            bool has_tail = false;
            if (perim) {
                if (auto tail = perim->get(successor); tail.cost >= 0) {
                    has_tail = true;
                    estimated = next_cost + tail.cost;
                    estimated_steps = next_depth + tail.depth;
                    next_packed |= terminal;
                }
            }
            State next_key = pdb_key;
            Cost next_pc = projection_cost, next_priority = estimated;
            if constexpr (Weighted) {
                int shift = t.weighted_shifts[tile], group = (shift / 16) * 65536;
                next_key ^= State(dest ^ blank) << shift;
                next_pc += t.weighted[group + ((next_key >> (16 * (shift / 16))) & 65535)] -
                           t.weighted[group + ((pdb_key >> (16 * (shift / 16))) & 65535)];
                next_priority = std::max(next_priority, next_cost + direction_cost(next_pc, dest, costs));
            }
            State next_unit_key = unit_key;
            if constexpr (Unit) {
                if (!has_tail) {
                    if (has_cutoff && Rank(next_priority, estimated_steps) >= cutoff) {
                        continue;
                    }
                    next_unit_key ^= State(blank ^ dest) << unit_shift(tile, t);
                    next_priority =
                        std::max(next_priority, combine(next_unit_key, estimated_steps - next_depth,
                                                        estimated, cheapest, t));
                }
            }
            if (has_cutoff) {
                if (Rank(next_priority, estimated_steps) >= cutoff) {
                    continue;
                }
                if (existing.cost < 0 && best.size() >= opts.limit) {
                    return at_limit(priority);
                }
            }
            best.save(successor, next_cost, next_depth, std::uint8_t((blank << 2) | direction));
            if (opts.keep && (estimated_steps == next_depth || has_tail)) {
                if (opts.phase) {
                    saved_moves = route(best, successor, dest, perim);
                    saved_cost = 0;
                    for (auto move : saved_moves) {
                        saved_cost += costs[move & 3];
                    }
                    cutoff = {saved_cost, saved_moves.size()};
                    has_cutoff = true;
                    if (publish(saved_moves, cutoff)) {
                        return {0, FALLBACK, expanded, 0};
                    }
                    switch_at = std::min(switch_at, expanded);
                    continue;
                }
                if (!perim || saved_cost < 0 ||
                    Rank(estimated, estimated_steps) < Rank(saved_cost, saved_steps)) {
                    saved_goal = successor;
                    saved_blank = dest;
                    saved_cost = estimated;
                    saved_steps = estimated_steps;
                    if (progress && Rank(saved_cost, saved_steps) < reported) {
                        auto found = route(best, saved_goal, saved_blank, perim);
                        Cost actual = 0;
                        for (auto move : found) {
                            actual += costs[move & 3];
                        }
                        if (publish(found, {actual, found.size()})) {
                            return {0, FALLBACK, expanded, 0};
                        }
                    }
                }
            }
            if (weight > 1) {
                estimated = next_cost + weight * (estimated - next_cost);
                estimated_steps = next_depth + weight * (estimated_steps - next_depth);
                next_priority = next_cost + weight * (next_priority - next_cost);
            }
            queue.emplace_back(next_priority, estimated_steps, -next_depth, next_cost, successor, next_packed,
                               estimated, next_key, next_pc, next_unit_key);
            std::push_heap(queue.begin(), queue.end(), compare);
        }
    }
    if (opts.phase && saved_cost >= 0) {
        return finish(SOLVED, saved_cost, saved_moves);
    }
    return finish(NOT_FOUND, 0, {});
}
template <class Store>
Result dispatch(State start, const Options &opts, const Tables &t, Move *out, int capacity, Progress progress) {
    if (t.pdb0) {
        return astar<Store, true, true>(start, opts, t, out, capacity, progress);
    }
    if (t.weighted) {
        return astar<Store, true, false>(start, opts, t, out, capacity, progress);
    }
    return astar<Store, false, false>(start, opts, t, out, capacity, progress);
}

extern "C" Result run_astar_with_progress(State start, const Options *opts, const Tables *t, Move *out,
                                          std::int32_t capacity, Progress progress) noexcept {
    try {
        if (opts->storage) {
            return dispatch<Flat>(start, *opts, *t, out, capacity, progress);
        }
        return dispatch<Map>(start, *opts, *t, out, capacity, progress);
    } catch (const std::exception &) {
        return {0, FALLBACK, 0, 0};
    }
}

extern "C" Result run_astar(State start, const Options *opts, const Tables *t, Move *out,
                            std::int32_t capacity) noexcept {
    return run_astar_with_progress(start, opts, t, out, capacity, nullptr);
}

constexpr int MAX_DEPTH = 80;
Result ida(State start, int blank, const int *start_keys, const std::uint8_t *t0, const std::uint8_t *t1,
           const std::uint8_t *t2, const std::int8_t *groups, const std::int8_t *shifts, int max_nodes,
           Move *moves) {
    const std::uint8_t *pdb[] = {t0, t1, t2};
    std::array<State, MAX_DEPTH + 1> states;
    constexpr int channel_size = 4;
    std::array<std::array<int, 2 * channel_size>, MAX_DEPTH + 1> keys;
    std::array<std::int8_t, MAX_DEPTH + 1> blanks, directions;
    std::array<int, MAX_DEPTH + 1> slots;
    constexpr int TT_SIZE = 1 << 17, MIN_REMAINING = 6;
    const bool use_cache = max_nodes >= 131072;
    std::vector<State> cached_states(use_cache ? TT_SIZE : 0);
    std::vector<std::uint16_t> cached_bounds(use_cache ? TT_SIZE : 0);
    int bound = std::max(start_keys[channel_size - 1], start_keys[2 * channel_size - 1]);
    bound += (bound ^ ((blank / 4 + blank % 4) & 1)) & 1;
    int expanded = 0;
    if (start == GOAL) {
        return {0, SOLVED, 0, 0};
    }
    for (; bound <= MAX_DEPTH && expanded < max_nodes; bound += 2) {
        ++expanded;
        int depth = 0;
        states[0] = start;
        blanks[0] = blank;
        directions[0] = 0;
        std::copy(start_keys, start_keys + 2 * channel_size, keys[0].begin());
        while (depth >= 0) {
            int direction = directions[depth];
            State state = states[depth];
            if (direction == 4 || depth == bound) {
                if (use_cache && depth && slots[depth] >= 0) {
                    int slot = slots[depth], previous = blanks[depth - 1];
                    int label = ((bound - depth) << 4) | previous;
                    int old = cached_bounds[slot];
                    if (cached_states[slot] != state || (old & 15) != previous || old < label) {
                        cached_states[slot] = state;
                        cached_bounds[slot] = label;
                    }
                }
                --depth;
                continue;
            }
            ++directions[depth];
            int from = blanks[depth], dest = neighbors[from][direction];
            if (dest < 0 || (depth && dest == blanks[depth - 1])) {
                continue;
            }
            int tile = tile_at(state, dest), delta = from ^ dest;
            int remain = bound - depth - 1;
            bool fits = true;
            for (int channel = 0; channel < 2; ++channel) {
                int offset = channel * channel_size, group = groups[16 * channel + tile];
                int old = keys[depth][offset + group];
                int displacement = channel == 0 ? delta : ((delta & 3) << 2) | (delta >> 2);
                int next = old ^ (displacement << shifts[16 * channel + tile]);
                int h = keys[depth][offset + 3] - pdb[group][old] + pdb[group][next];
                if (h > remain) {
                    fits = false;
                    break;
                }
                for (int g = 0; g < 3; ++g) {
                    keys[depth + 1][offset + g] = keys[depth][offset + g];
                }
                keys[depth + 1][offset + group] = next;
                keys[depth + 1][offset + 3] = h;
            }
            if (!fits) {
                continue;
            }
            State successor = slide(state, tile, from, dest);
            moves[depth] = Move((tile << 2) | direction);
            if (successor == GOAL) {
                return {0, SOLVED, expanded, depth + 1};
            }
            if (use_cache) {
                int slot = -1;
                if (remain >= MIN_REMAINING) {
                    State hash = (successor ^ (successor >> 32) ^ State(from)) * 0xbf58476d1ce4e5b9ULL;
                    slot = (hash ^ (hash >> 31)) & (TT_SIZE - 1);
                    int known = cached_bounds[slot];
                    if ((known >> 4) >= remain && (known & 15) == from && cached_states[slot] == successor) {
                        continue;
                    }
                }
                slots[depth + 1] = slot;
            }
            if (expanded >= max_nodes) {
                return {0, LIMIT, expanded, 0};
            }
            ++expanded;
            ++depth;
            states[depth] = successor;
            blanks[depth] = dest;
            directions[depth] = 0;
        }
    }
    return {0, expanded >= max_nodes ? LIMIT : NOT_FOUND, expanded, 0};
}

extern "C" Result run_ida(State start, int blank, const int *keys, const std::uint8_t *t0,
                          const std::uint8_t *t1, const std::uint8_t *t2, const std::int8_t *groups,
                          const std::int8_t *shifts, std::int32_t cap, Move *moves) noexcept {
    try {
        return ida(start, blank, keys, t0, t1, t2, groups, shifts, cap, moves);
    } catch (const std::exception &) {
        return {0, FALLBACK, 0, 0};
    }
}

#include "weighted_ida.hpp"
