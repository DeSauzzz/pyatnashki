// Exact reverse BFS on the quotient graph of zero-cost blank moves.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

struct Edge {
    int from;
    int map;
};
struct Component {
    std::vector<Edge> incoming;
    std::vector<uint16_t> current;
    std::vector<uint16_t> next;
    std::vector<uint64_t> visited;
};
struct Shape {
    uint16_t mask;
    int component_count = 0;
    int first = 0;
    std::array<int, 16> component{};
};

int bit(int cell) { return 1 << cell; }
int bottom(int mask) { return __builtin_ctz(mask); }
int pop(int mask) { return __builtin_popcount(mask); }

int rank_permutation(const std::array<int, 8>& permutation, int k) {
    int used = 0;
    int rank = 0;
    for (int i = 0; i < k; ++i) {
        const int p = permutation[i];
        rank = rank * (k - i) + p - pop(used & (bit(p) - 1));
        used |= bit(p);
    }
    return rank;
}

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 10) throw std::invalid_argument("output followed by 2 to 8 tile labels");
    const int k = argc - 2;
    int previous_tile = 0;
    int goal_mask = 0;
    for (int i = 0; i < k; ++i) {
        const int tile = std::stoi(argv[i + 2]);
        if (tile <= previous_tile || tile > 15)
            throw std::invalid_argument("tile labels must be increasing and in [1, 15]");
        previous_tile = tile;
        goal_mask |= bit(tile - 1);
    }

    int factorial = 1;
    for (int i = 2; i <= k; ++i) factorial *= i;
    std::vector<Shape> shapes;
    std::vector<Component> components;
    std::array<int, 1 << 16> shape_index{};
    std::array<int, 16> neighbors{};
    for (int c = 0; c < 16; ++c) {
        if (c >= 4) neighbors[c] |= bit(c - 4);
        if (c < 12) neighbors[c] |= bit(c + 4);
        if (c % 4 != 0) neighbors[c] |= bit(c - 1);
        if (c % 4 != 3) neighbors[c] |= bit(c + 1);
    }
    for (int mask = 0; mask < (1 << 16); ++mask) {
        if (pop(mask) != k) continue;
        shape_index[mask] = static_cast<int>(shapes.size());
        auto& shape = shapes.emplace_back();
        shape.mask = mask;
        shape.first = static_cast<int>(components.size());
        int left = 65535 ^ mask;
        while (left) {
            int queue = left & -left;
            const int comp = static_cast<int>(components.size());
            auto& component = components.emplace_back();
            component.visited.resize((factorial + 63) / 64);
            ++shape.component_count;
            left ^= queue;
            while (queue) {
                const int c = bottom(queue);
                queue &= queue - 1;
                shape.component[c] = comp;
                const int added = left & neighbors[c];
                queue |= added;
                left ^= added;
            }
        }
    }

    // For each old/new slot pair, precompute how changing the sorted cell
    // order transforms the permutation rank. The rank maps depend only on k.
    std::vector<std::vector<uint16_t>> maps(k * k, std::vector<uint16_t>(factorial));
    std::array<int, 8> permutation{};
    for (int i = 0; i < k; ++i) permutation[i] = i;
    for (int p = 0; p < factorial; ++p) {
        for (int old = 0; old < k; ++old) {
            for (int move = 0; move < k; ++move) {
                auto shifted = permutation;
                for (int tile = 0; tile < k; ++tile) {
                    const int v = permutation[tile];
                    if (v == old) shifted[tile] = move;
                    else if (old < v && v <= move) --shifted[tile];
                    else if (move <= v && v < old) ++shifted[tile];
                }
                maps[old * k + move][p] = rank_permutation(shifted, k);
            }
        }
        std::next_permutation(permutation.begin(), permutation.begin() + k);
    }

    for (const auto& shape : shapes) {
        for (int empty = 65535 ^ shape.mask; empty; empty &= empty - 1) {
            const int blank = bottom(empty);
            for (int adjacent = neighbors[blank] & shape.mask; adjacent; adjacent &= adjacent - 1) {
                const int tile = bottom(adjacent);
                const int moved = shape.mask ^ bit(tile) ^ bit(blank);
                const auto& next = shapes[shape_index[moved]];
                const int old = pop(shape.mask & (bit(tile) - 1));
                const int slot = pop(moved & (bit(blank) - 1));
                components[next.component[tile]].incoming.push_back({shape.component[blank], old * k + slot});
            }
        }
    }

    const size_t entries = static_cast<size_t>(shapes.size()) * factorial;
    std::vector<uint8_t> projected(entries, 255);
    const int gi = shape_index[goal_mask];
    const int gc = shapes[gi].component[15];
    projected[static_cast<size_t>(gi) * factorial] = 0;
    components[gc].current.push_back(0);
    components[gc].visited[0] = 1;

    const double start = omp_get_wtime();
    size_t projected_count = 1;
    size_t expanded = 1;
    for (int depth = 1; depth < 255; ++depth) {
        size_t additions = 0;
        size_t visits = 0;
        #pragma omp parallel for schedule(guided, 16) reduction(+:additions,visits)
        for (int i = 0; i < static_cast<int>(shapes.size()); ++i) {
            const auto& shape = shapes[i];
            uint8_t* const dist = projected.data() + static_cast<size_t>(i) * factorial;
            for (int j = shape.first; j < shape.first + shape.component_count; ++j) {
                auto& dest = components[j];
                for (const auto [from, map] : dest.incoming) {
                    const auto& ranks = maps[map];
                    for (const auto p : components[from].current) {
                        const int q = ranks[p];
                        const uint64_t marker = uint64_t{1} << (q & 63);
                        auto& visited = dest.visited[q >> 6];
                        if (visited & marker) continue;
                        visited |= marker;
                        dest.next.push_back(q);
                        if (dist[q] == 255) {
                            dist[q] = depth;
                            ++additions;
                        }
                    }
                }
                visits += dest.next.size();
            }
        }
        projected_count += additions;
        expanded += visits;
        std::printf("tiles=%d depth=%d frontier=%zu projected=%zu/%zu elapsed=%.2f s\n",
                    k, depth, visits, projected_count, entries, omp_get_wtime() - start);
        std::fflush(stdout);
        if (projected_count == entries) break;
        if (!visits) throw std::runtime_error("incomplete database");
        for (auto& comp : components) {
            comp.current.swap(comp.next);
            comp.next.clear();
        }
    }
    if (projected_count != entries) throw std::runtime_error("PDB distance overflow");
    std::ofstream out(argv[1], std::ios::binary);
    // The Python driver fills the CRC32 before publishing the table.
    const char header[4] = {};
    out.write(header, sizeof(header));
    out.write(reinterpret_cast<const char*>(projected.data()), projected.size());
    out.close();
    if (!out)
        throw std::runtime_error("could not write table");
    std::printf("Done %d tiles, %zu bytes, %zu component/rank pairs\n", k, entries, expanded);
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
