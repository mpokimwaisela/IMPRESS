#pragma once

#include <random>
#include <vector>

class KMeansQuantizer {
public:
    KMeansQuantizer(int n_clusters, int dimension, int n_iter = 20);

    void Train(const std::vector<float> &vectors, int n_samples);

    /// FAISS-style training: subsample min(n_samples, max_train_points) vectors
    /// before running k-means.  Default max_train_points = 256 * n_clusters.
    void TrainSubsampled(const std::vector<float> &vectors, int n_samples,
                         int max_train_points = -1);

    void SetCentroids(const std::vector<float> &centroids);
    std::vector<int> Search(const std::vector<float> &query, int n_probe) const;

    const std::vector<float> &centroids() const { return centroids_; }
    int n_clusters() const { return n_clusters_; }
    int dimension() const { return dimension_; }

private:
    void KMeansPlusPlusInit(const std::vector<float> &vectors, int n_samples);
    void AssignToCentroids(const std::vector<float> &vectors, int n_samples,
                           std::vector<int> *assignments) const;
    static float L2Sqr(const float *a, const float *b, int d);

    int n_clusters_;
    int dimension_;
    int n_iter_;
    std::vector<float> centroids_;
    mutable std::mt19937 rng_;
};
