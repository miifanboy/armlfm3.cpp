// armlfm3.cpp - minimal pthread thread pool (zero external dependencies)
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>

namespace af3 {

class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 1);
    ~ThreadPool();
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool & operator=(const ThreadPool &) = delete;

    int n_threads() const { return n_threads_; }

    // Splits [0, total) into n_threads contiguous ranges; the calling thread runs
    // range 0 and workers run the rest. Blocks until every range is finished.
    void parallel_for(i64 total, const std::function<void(int tid, i64 begin, i64 end)> & fn) const;

private:
    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    mutable std::mutex m_;
    mutable std::condition_variable cv_start_;
    mutable std::condition_variable cv_done_;
    mutable const std::function<void(int, i64, i64)> * job_ = nullptr;
    mutable i64 job_total_ = 0;
    mutable u64 generation_ = 0;
    mutable int pending_ = 0;
    mutable bool stop_ = false;

    void worker_loop(int tid);
};

} // namespace af3
