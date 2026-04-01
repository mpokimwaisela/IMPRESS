#pragma once

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

enum class ScoreOrder {
    LowerIsBetter,
    HigherIsBetter
};

template <typename IdT, typename ScoreT>
std::vector<int> TopKIdsByScore(const std::vector<IdT> &ids,
                                const std::vector<ScoreT> &scores,
                                int k,
                                ScoreOrder order)
{
    if (ids.size() != scores.size()) {
        throw std::invalid_argument("ids and scores sizes must match");
    }

    const int k_use = std::min(k, static_cast<int>(ids.size()));
    if (k_use <= 0) {
        return {};
    }

    std::vector<std::pair<ScoreT, int>> ranked;
    ranked.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        ranked.emplace_back(scores[i], static_cast<int>(ids[i]));
    }

    auto better = [order](const auto &lhs, const auto &rhs) {
        if (order == ScoreOrder::HigherIsBetter) {
            return lhs.first > rhs.first;
        }
        return lhs.first < rhs.first;
    };

    if (k_use < static_cast<int>(ranked.size())) {
        auto nth = ranked.begin() + k_use;
        std::nth_element(ranked.begin(), nth, ranked.end(), better);
        std::sort(ranked.begin(), nth, better);
    } else {
        std::sort(ranked.begin(), ranked.end(), better);
    }

    std::vector<int> top_ids;
    top_ids.reserve(static_cast<size_t>(k_use));
    for (int i = 0; i < k_use; ++i) {
        top_ids.push_back(ranked[static_cast<size_t>(i)].second);
    }
    return top_ids;
}
