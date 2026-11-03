#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <parlay/primitives.h>

#include "hnsw_router.h"
#include "kmeans_tree_router.h"
#include "metis_io.h"
#include "overlapping_partitioning.h"
#include "partitioning.h"
#include "points_io.h"

// Offline pipeline: graph-partition a point set (optionally with overlapping
// assignments), train a KMeansTreeRouter on the resulting clusters, extract
// routing points, and build an HNSW index over them. Outputs are consumed by
// IMPRESS as an alternative to balanced k-means + CentroidIndex.
//
// Usage:
//   ./BuildGPIndex <input.fbin> <output-prefix> <k> [default|strong]
//                  [--max-corpus N] [--overlap F]
//
// When --overlap is omitted or 0.0, produces plain GP artifacts:
//   <prefix>.k=<k>.GP.assignments               one int per line, length N
//   <prefix>.k=<k>.GP.routing_points.fbin
//   <prefix>.k=<k>.GP.routing.hnsw
//   <prefix>.k=<k>.GP.routing.hnsw.routing_index_partition
//
// When --overlap F (F > 0), runs OverlappingGraphPartitioning (which silently
// recomputes the number of shards to fit (1+F)*N assignments at the same
// max_cluster_size). Produces OGP artifacts under a distinct suffix:
//   <prefix>.k=<k>.OGP.o=<F>.clusters
//       text: header "<actual_num_shards> <n_points>", then one line per
//       cluster = space-separated point IDs belonging to that cluster.
//   <prefix>.k=<k>.OGP.o=<F>.routing_points.fbin
//   <prefix>.k=<k>.OGP.o=<F>.routing.hnsw
//   <prefix>.k=<k>.OGP.o=<F>.routing.hnsw.routing_index_partition

namespace {

std::string FormatOverlap(double overlap) {
    // Stable filename-safe string: 0.2 -> "0.2", 0.25 -> "0.25".
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", overlap);
    return std::string(buf);
}

void WriteClustersFile(const std::string& path, const Clusters& clusters,
                       uint32_t n_points) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open for write: " + path);
    out << clusters.size() << " " << n_points << "\n";
    for (const auto& cluster : clusters) {
        bool first = true;
        for (uint32_t pid : cluster) {
            if (!first) out << " ";
            out << pid;
            first = false;
        }
        out << "\n";
    }
}

void ReportClusterBalance(const Clusters& clusters, uint32_t n_points) {
    size_t min_sz = clusters.empty() ? 0 : clusters[0].size();
    size_t max_sz = 0;
    size_t total = 0;
    for (const auto& c : clusters) {
        min_sz = std::min(min_sz, c.size());
        max_sz = std::max(max_sz, c.size());
        total += c.size();
    }
    const double avg = clusters.empty() ? 0.0
                                        : static_cast<double>(total) /
                                              static_cast<double>(clusters.size());
    std::cout << "Clusters: " << clusters.size()
              << "  min=" << min_sz << "  max=" << max_sz
              << "  avg=" << avg
              << "  total_assignments=" << total
              << "  duplication=" << static_cast<double>(total) / n_points
              << "\n";
}

}  // namespace

int main(int argc, const char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: ./BuildGPIndex <input.fbin> <output-prefix> <k> "
                     "[default|strong] [--max-corpus N] [--overlap F]\n";
        std::abort();
    }

    std::string input_file = argv[1];
    std::string output_prefix = argv[2];
    std::string k_str = argv[3];
    int k = std::stoi(k_str);

    bool strong = false;
    int64_t max_corpus = -1;
    double overlap = 0.0;

    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "default") {
            strong = false;
        } else if (arg == "strong") {
            strong = true;
        } else if (arg == "--max-corpus" && i + 1 < argc) {
            max_corpus = std::stoll(argv[++i]);
        } else if (arg == "--overlap" && i + 1 < argc) {
            overlap = std::stod(argv[++i]);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    const bool use_overlap = overlap > 0.0;
    const std::string tag = use_overlap
                                ? (".OGP.o=" + FormatOverlap(overlap))
                                : ".GP";
    const std::string base = output_prefix + ".k=" + k_str + tag;
    const std::string assignments_file = base + ".assignments";   // GP only
    const std::string clusters_file = base + ".clusters";         // OGP only
    const std::string routing_points_file = base + ".routing_points.fbin";
    const std::string hnsw_file = base + ".routing.hnsw";

    // -- 1. Load points --
    PointSet points = ReadPoints(input_file, max_corpus);
    const uint32_t dim = points.d;
    const uint32_t n_points = points.n;
    std::cout << "Loaded " << n_points << " points, d=" << dim
              << "  mode=" << (use_overlap ? "OGP" : "GP");
    if (use_overlap) std::cout << "  overlap=" << overlap;
    std::cout << "\n";

    // GraphPartitioning / OverlappingGraphPartitioning both call points.Drop()
    // internally. We need points again to train the router, so keep a copy.
    // Memory cost = one extra corpus.
    PointSet points_copy;
    points_copy.n = points.n;
    points_copy.d = points.d;
    points_copy.coordinates = points.coordinates;

    // -- 2. Partitioning --
    Timer timer;
    timer.Start();
    const double eps = 0.05;
    Clusters clusters;
    if (use_overlap) {
        clusters = OverlappingGraphPartitioning(points, k, eps, overlap, strong);
        std::cout << "OverlappingGraphPartitioning took " << timer.Stop() << " s\n";
        ReportClusterBalance(clusters, n_points);
        WriteClustersFile(clusters_file, clusters, n_points);
        std::cout << "Wrote clusters -> " << clusters_file << "\n";
    } else {
        std::vector<int> partition = GraphPartitioning(points, k, eps, strong);
        std::cout << "GraphPartitioning took " << timer.Stop() << " s\n";
        if (static_cast<int>(partition.size()) != static_cast<int>(n_points)) {
            throw std::runtime_error("Partition length mismatch vs input points");
        }
        WriteMetisPartition(partition, assignments_file);
        std::cout << "Wrote assignments -> " << assignments_file << "\n";
        clusters = ConvertPartitionToClusters(partition);
        ReportClusterBalance(clusters, n_points);
    }
    const int num_shards = static_cast<int>(clusters.size());

    // -- 3. Train KMeansTreeRouter on points + clusters --
    timer.Start();
    KMeansTreeRouterOptions options{
        .num_centroids = 32,
        .min_cluster_size = 200,
        .budget = 50000,
        .search_budget = 5000,
    };
    KMeansTreeRouter kmtr;
    kmtr.Train(points_copy, clusters, options);
    std::cout << "KMeansTreeRouter training took " << timer.Stop() << " s\n";

    auto [routing_points, routing_index_partition] = kmtr.ExtractPoints();
    std::cout << "Extracted " << routing_points.n << " routing points\n";

    // -- 4. Persist routing points (fbin format) --
    WritePoints(routing_points, routing_points_file);
    std::cout << "Wrote routing points -> " << routing_points_file << "\n";

    // -- 5. Build HNSW router and serialize --
    timer.Start();
    HNSWRouter hnsw_router(
        routing_points, num_shards, routing_index_partition,
        HNSWParameters{ .M = 16, .ef_construction = 200, .ef_search = 200 });
    hnsw_router.Train(routing_points);
    std::cout << "HNSW router training took " << timer.Stop() << " s\n";

    hnsw_router.Serialize(hnsw_file);
    std::cout << "Wrote HNSW index -> " << hnsw_file << "\n";
    std::cout << "Wrote routing partition -> "
              << (hnsw_file + ".routing_index_partition") << "\n";

    std::cout << "Done. Summary:\n"
              << "  N=" << n_points << " D=" << dim
              << " requested_k=" << k
              << " actual_shards=" << num_shards
              << " num_routing_points=" << routing_points.n << "\n";
    return 0;
}
